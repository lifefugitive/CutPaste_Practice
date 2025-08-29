import torch
from torch.nn import functional as F
from torchvision import transforms
import torch.utils.data
import pytorch_lightning as pl
from model import CutPasteNet
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from dataset import MVTecAD
from torch import optim
from pathlib import Path
import argparse


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pretrained', action='store_true', help='Use pretrained encoder')
    parser.add_argument('--dataset_path', help='Path to training dataset, e.g., "bottle/train"')
    parser.add_argument('--dims', default=[512, 512, 512, 512, 512, 512, 512, 512, 128], help='Hidden units per layer')
    parser.add_argument('--num_class', default=3, type=int)
    parser.add_argument('--encoder', default='resnet18')
    parser.add_argument('--learning_rate', default=0.03)
    parser.add_argument('--momentum', default=0.9)
    parser.add_argument('--weight_decay', default=0.00003)
    parser.add_argument('--num_epochs', default=100, type=int)
    parser.add_argument('--num_gpus', default=0, type=int, help='Number of GPUs to use (0 for CPU)')
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--input_size', default=256)
    parser.add_argument('--log_dir', default='tb_logs')
    parser.add_argument('--log_dir_name', default='exp1')
    parser.add_argument('--checkpoint_filename', default='weights')
    parser.add_argument('--monitor_checkpoint', default='train_loss')
    parser.add_argument('--monitor_checkpoint_mode', default='min')
    parser.add_argument('--localization', action='store_true', help='Train on 64x64 cropped patches if True')
    return parser.parse_args()


class CutPaste(pl.LightningModule):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)
        self.model = CutPasteNet(encoder=hparams.encoder,
                                 pretrained=hparams.pretrained,
                                 dims=hparams.dims,
                                 num_class=int(hparams.num_class))
        self.criterion = torch.nn.CrossEntropyLoss()
    
    def train_dataloader(self):
        dataset = MVTecAD(train_images=self.hparams.dataset_path,
                          image_size=self.hparams.input_size,
                          mode='train',
                          localization=self.hparams.localization)
        return torch.utils.data.DataLoader(dataset,
                                           batch_size=self.hparams.batch_size,
                                           num_workers=4,
                                           shuffle=True)
    
    def test_dataloader(self):
        dataset = MVTecAD(train_images=self.hparams.dataset_path,
                          image_size=self.hparams.input_size,
                          mode='test',
                          localization=self.hparams.localization)
        return torch.utils.data.DataLoader(dataset,
                                           batch_size=self.hparams.batch_size,
                                           shuffle=False)
    
    def forward(self, x):
        logits, embeds = self.model(x)
        return logits, embeds

    def configure_optimizers(self):
        optimizer = optim.SGD(self.parameters(),
                              lr=self.hparams.learning_rate,
                              momentum=self.hparams.momentum,
                              weight_decay=self.hparams.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer,
                                                                   T_0=self.hparams.num_epochs)
        return [optimizer], [scheduler]
    
    def training_step(self, batch, batch_idx):
        x = torch.cat(batch, axis=0)
        y = torch.arange(len(batch))
        y = y.repeat_interleave(len(batch[0]))
        logits, _ = self(x)
        loss = self.criterion(logits, y)
        predicted = torch.argmax(logits, axis=1)
        accuracy = torch.true_divide(torch.sum(predicted == y), predicted.size(0))
        self.log("train_loss", loss)
        self.log("train_acc", accuracy)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits, _ = self(x)
        loss = self.criterion(logits, y)
        self.log("test_loss", loss)
        return loss


if __name__ == "__main__":
    args = get_args()
    
    NAME_CKPT = args.checkpoint_filename + "-" + Path(args.dataset_path).parent.stem \
        if args.checkpoint_filename == "weights" else args.checkpoint_filename
    
    logger = TensorBoardLogger(args.log_dir, name=args.log_dir_name)
    checkpoint_dir = Path(logger.save_dir) / logger.name / f"version_{logger.version}" / "checkpoints"
    
    checkpoint_callback = ModelCheckpoint(
        monitor=args.monitor_checkpoint,
        dirpath=str(checkpoint_dir),
        filename=NAME_CKPT,
        mode=args.monitor_checkpoint_mode
    )
    
    model = CutPaste(hparams=args)
    
    trainer = Trainer(
        logger=logger,
        callbacks=[checkpoint_callback],
        max_epochs=args.num_epochs,
        accelerator='cpu',  # CPU 전용
        devices=1            # CPU 한 개 사용
    )
    
    trainer.fit(model)
