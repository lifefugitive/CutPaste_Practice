import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from cutpaste import CutPaste
from model import CutPasteNet
from dataset import CutPaste_Dataet
from sklearn.neighbors import KernelDensity
from sklearn.metrics import roc_curve, auc
import numpy as np
import os
from glob import glob
from PIL import Image

# -----------------------------
# 사용자 설정
# -----------------------------
data_folder = "bottle"   # 테스트할 이미지 폴더
batch_size = 1
device = 'cpu'
# -----------------------------

# -----------------------------
# 학습 체크포인트 자동 찾기
# -----------------------------
logdirs = glob("logdirs/*/checkpoints/*.ckpt")
if len(logdirs) == 0:
    raise FileNotFoundError("체크포인트 파일이 logdirs/*/checkpoints/ 안에 없습니다. 먼저 train_cpu.py로 학습하세요.")
checkpoint_path = logdirs[-1]  # 최신 체크포인트 사용
print("Using checkpoint:", checkpoint_path)

# -----------------------------
# 모델 로드
# -----------------------------
model = CutPasteNet(pretrained=False)
state_dict = torch.load(checkpoint_path, map_location=device)['state_dict']
state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
model.load_state_dict(state_dict)
model.to(device)
model.eval()

# -----------------------------
# 데이터셋 정의
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

class SingleFolderDataset(torch.utils.data.Dataset):
    def __init__(self, folder, transform=None):
        self.images = [os.path.join(folder, f) for f in os.listdir(folder) 
                       if f.lower().endswith(('.png','.jpg','.jpeg'))]
        self.transform = transform
        self.labels = [0 if 'good' in f else 1 for f in self.images]  # 파일명에 'good' 포함 = 정상

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

dataset = SingleFolderDataset(data_folder, transform=transform)
loader = DataLoader(dataset, batch_size=batch_size)

# -----------------------------
# 임베딩 계산
# -----------------------------
embeds = []
labels = []
with torch.no_grad():
    for imgs, lbls in loader:
        _, feat = model(imgs.to(device))
        embeds.append(feat.cpu())
        labels.append(torch.tensor(lbls))

embeds = torch.cat(embeds).numpy()
labels = np.array([l.item() for l in torch.cat(labels)])

# -----------------------------
# GDE 이상 점수
# -----------------------------
kde = KernelDensity().fit(embeds)
scores = -kde.score_samples(embeds)
scores /= np.linalg.norm(scores)

# -----------------------------
# AUROC 계산
# -----------------------------
fpr, tpr, _ = roc_curve(labels, scores)
roc_auc_val = auc(fpr, tpr)
print(f"AUROC: {roc_auc_val:.4f}")
