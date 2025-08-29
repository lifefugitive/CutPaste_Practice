# anomaly_detection_mvtc_cpu.py
import os, argparse, pickle, pathlib
from glob import glob
from PIL import Image
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.neighbors import KernelDensity
from sklearn.metrics import roc_curve, auc
from sklearn.manifold import TSNE
from sklearn.utils import shuffle
import matplotlib.pyplot as plt

from model import CutPasteNet

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True, help='ckpt path')
    p.add_argument('--data', required=True, help='MVTec root (e.g., bottle)')
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--save_exp', default='anomaly_exp')
    p.add_argument('--device', default='cpu')
    return p.parse_args()

# same preprocessing as dataset.py
def make_transform(image_size=(256,256), localization=False):
    if not isinstance(image_size, tuple):
        image_size = (image_size, image_size)
    crop_size = (64,64) if localization else image_size
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

class AnomalyDetection:
    def __init__(self, ckpt, batch_size=8, device='cpu'):
        self.device = device
        self.batch_size = batch_size
        self.model = self.load_model(ckpt)

    def load_model(self, ckpt):
        m = CutPasteNet(pretrained=False)
        sd = torch.load(ckpt, map_location=self.device)['state_dict']
        sd = {k.replace('model.', ''): v for k,v in sd.items()}
        m.load_state_dict(sd)
        m.to(self.device)
        m.eval()
        return m

    # train/good -> embeddings (CutPaste dataset produces lists; here use original images + cutpaste variants if needed)
    def create_train_embeds(self, train_good_dir, transform):
        paths = []
        for root,_,files in os.walk(train_good_dir):
            for f in files:
                if f.lower().endswith(('.png','.jpg','.jpeg','.bmp','.tiff')):
                    paths.append(os.path.join(root,f))
        if len(paths) == 0:
            raise RuntimeError(f"No training images in {train_good_dir}")
        embeds = []
        with torch.no_grad():
            for i in range(0, len(paths), self.batch_size):
                batch_paths = paths[i:i+self.batch_size]
                imgs = [transform(Image.open(p).convert('RGB')) for p in batch_paths]
                x = torch.stack(imgs).to(self.device)
                _, e = self.model(x)
                embeds.append(e.cpu().numpy())
        return np.vstack(embeds)

    # build test set = good + defect, labels: 0 good, 1 defect
    def create_test_embeds_and_labels(self, good_dir, defect_dir, transform):
        good_paths = [os.path.join(dp, f) for dp,_,fs in os.walk(good_dir) for f in fs if f.lower().endswith(('.png','.jpg','.jpeg'))]
        defect_paths = [os.path.join(dp, f) for dp,_,fs in os.walk(defect_dir) for f in fs if f.lower().endswith(('.png','.jpg','.jpeg'))]
        if len(defect_paths) == 0:
            raise RuntimeError(f"No defect images in {defect_dir}")
        paths = good_paths + defect_paths
        labels = np.array([0]*len(good_paths) + [1]*len(defect_paths))
        embeds = []
        with torch.no_grad():
            for i in range(0, len(paths), self.batch_size):
                batch = paths[i:i+self.batch_size]
                imgs = [transform(Image.open(p).convert('RGB')) for p in batch]
                x = torch.stack(imgs).to(self.device)
                _, e = self.model(x)
                embeds.append(e.cpu().numpy())
        return np.vstack(embeds), labels

    @staticmethod
    def fit_kde(train_embeds, save_path=None):
        kde = KernelDensity().fit(train_embeds)
        if save_path:
            os.makedirs(save_path, exist_ok=True)
            pickle.dump(kde, open(os.path.join(save_path,'GDE.sav'),'wb'))
        return kde

    @staticmethod
    def kde_scores(embeds, kde):
        s = kde.score_samples(embeds)
        return -s / np.linalg.norm(-s)

    @staticmethod
    def save_roc(labels, scores, save_dir, name):
        fpr, tpr, _ = roc_curve(labels, scores)
        roc_auc = auc(fpr,tpr)
        plt.figure()
        plt.plot(fpr,tpr,label=f'AUC={roc_auc:.3f}')
        plt.plot([0,1],[0,1],'r--')
        plt.xlabel('FPR'); plt.ylabel('TPR'); plt.legend(loc='lower right')
        plt.title(name)
        plt.savefig(os.path.join(save_dir, f'{name}_roc.png'))
        plt.close()
        return roc_auc

    @staticmethod
    def save_tsne(embeds, labels, save_dir, name):
        emb_shuf, lbl_shuf = shuffle(embeds, labels)
        tsne = TSNE(n_components=2, init='pca', perplexity=28, n_iter=1000)
        res = tsne.fit_transform(emb_shuf)
        plt.figure(figsize=(6,6))
        for lab in np.unique(lbl_shuf):
            sel = res[lbl_shuf==lab]
            plt.scatter(sel[:,0], sel[:,1], s=6, label=str(lab))
        plt.legend(); plt.title(name)
        plt.savefig(os.path.join(save_dir, f'{name}_tsne.png')); plt.close()

def main():
    args = get_args()
    transform = make_transform((256,256), localization=False)
    os.makedirs(args.save_exp, exist_ok=True)
    train_good = os.path.join(args.data, 'train', 'good')
    if not os.path.isdir(train_good):
        raise RuntimeError(f"Cannot find train/good at {train_good}")

    detector = AnomalyDetection(args.checkpoint, batch_size=args.batch_size, device=args.device)
    train_embeds = detector.create_train_embeds(train_good, transform)
    # iterate all defect folders inside test except 'good'
    test_root = os.path.join(args.data, 'test')
    defects = [d for d in sorted(glob(os.path.join(test_root,'*'))) if os.path.isdir(d) and os.path.basename(d).lower()!='good']
    results_file = os.path.join(args.save_exp, 'AUC_results.txt')
    with open(results_file, 'w') as rf:
        rf.write('defect\tAUC\n')
        for defect_dir in defects:
            name = os.path.basename(defect_dir)
            print(f'Processing: {name}')
            save_dir = os.path.join(args.save_exp, name); os.makedirs(save_dir, exist_ok=True)
            try:
                test_embeds, test_labels = detector.create_test_embeds_and_labels(os.path.join(test_root,'good'), defect_dir, transform)
            except RuntimeError as e:
                print(f"Skipping {name}: {e}"); continue
            kde = detector.fit_kde(train_embeds, save_dir)
            scores = detector.kde_scores(test_embeds, kde)
            auc_val = detector.save_roc(test_labels, scores, save_dir, name)
            detector.save_tsne(np.concatenate([test_embeds, train_embeds]), np.concatenate([test_labels, np.full(train_embeds.shape[0], 2)]), save_dir, name)
            rf.write(f'{name}\t{auc_val:.3f}\n')
            print(f'{name} AUC={auc_val:.3f}')
    print('Done. Results in', args.save_exp)

if __name__ == '__main__':
    main()