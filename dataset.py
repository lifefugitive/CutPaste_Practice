from torch.utils.data import Dataset
from torchvision import datasets
import torchvision.transforms as transforms
from PIL import Image
from cutpaste import CutPaste
import os

class CutPaste_Dataet(Dataset):
    def __init__(self, train_images=None, test_images=None, image_size=(256,256), mode='train', cutpaste_type='3way',
                 localization=False):
        self.mode = mode
        self.train_images = train_images
        self.test_images = test_images
        self.cutpaste_transform = CutPaste(type=cutpaste_type)

        if type(image_size) is not tuple: 
            image_size = (image_size, image_size)

        self.crop_size = (64,64) if localization else image_size

        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomCrop(self.crop_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        if self.train_images and self.mode == 'train':
            self.images = self._get_all_images(self.train_images)

        elif self.test_images and self.mode == 'test':
            self.images = datasets.ImageFolder(self.test_images, transform=self.transform)

        elif self.train_images and self.mode == 'test':
            self.images = datasets.ImageFolder(self.train_images, transform=self.transform)

        else:
            raise ValueError('Please specify dataset path and mode')

    def _get_all_images(self, folder):
        """하위 폴더 유무 상관없이 모든 이미지 파일 가져오기"""
        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
        all_images = []
        for root, _, files in os.walk(folder):
            for file in files:
                if file.lower().endswith(image_extensions):
                    all_images.append(os.path.join(root, file))
        return all_images

    def __len__(self):
        return len(self.images)

    def __getitem__(self, item):
        if self.mode == 'train':
            image_path = self.images[item]
            image = Image.open(image_path).convert('RGB')
            out = self.cutpaste_transform(image)
            transformed = [self.transform(i) for i in out]
            return transformed
        else:
            image, label = self.images.samples[item]
            image = Image.open(image).convert('RGB')
            image = self.transform(image)
            return image, label


class MVTecAD(CutPaste_Dataet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.mode == 'test':
            self.images.samples = [
                (d, 0) if i == self.images.class_to_idx['good'] else (d, 1)
                for d, i in self.images.samples
            ]
