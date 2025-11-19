import torch
from torch import nn
import cv2
from glob import glob

class ImageEmbedder(nn.Module):
    def __init__(self, img_size=512, patch_size=16, in_chans=3, embed_dim=768):
        super(ImageEmbedder, self).__init__()
        self.img_size = img_size
        self.patch_size=patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        if len(x.shape) != 4:
            raise ValueError(
                "Input tensor must be 4-dimensional (B, C, H, W)"
            )
        elif x.shape[2] != self.img_size or x.shape[3] != self.img_size:
            raise ValueError(
                f"Input images size must be {self.img_size}x{self.img_size}"
            )
        
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)

        return x
    
class ViTEmbedder(nn.Module):
    def __init__(self, img_size=512, patch_size=16, in_chans=3, embed_dim=768):
        super(ViTEmbedder, self).__init__()

        self.patch_embedder = ImageEmbedder(img_size, patch_size, in_chans, embed_dim)
        self.num_patches = self.patch_embedder.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))

        self.dropout = nn.Dropout(p=0.1)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        B = x.shape[0]

        x = self.patch_embedder(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)

        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.pos_embed

        x = self.dropout(x)

        return x
    

if __name__ == "__main__":
    ROOT_DIR = 'data'
    img_names = glob("*.jpg", root_dir=ROOT_DIR)

    imgs = []
    for name in img_names:
        img = cv2.imread(f"{ROOT_DIR}/{name}")
        img = cv2.resize(img, (512, 512))
        img = torch.tensor(img).permute(2, 0, 1).float() / 255.0
        imgs.append(img)

    imgs = torch.stack(imgs, dim=0)

    embedder = ViTEmbedder(img_size=512, patch_size=16, in_chans=3, embed_dim=768)
    embeddings = embedder(imgs)

    print(embeddings)
    print(embeddings.shape)  # Expected shape: (B, num_patches + 1, embed_dim)