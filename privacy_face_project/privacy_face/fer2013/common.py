import os,sys,json,hashlib
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
import torch
from torch import nn
from torchvision import models,transforms as T
from PIL import Image
R=Path(__file__).resolve().parent
C=['angry','disgust','fear','happy','sad','surprise','neutral']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()

def build_trained(path):
 d=torch.load(path,map_location='cpu',weights_only=False)
 m=models.resnet18(weights=None);m.conv1=nn.Conv2d(1,64,7,stride=2,padding=3,bias=False);m.fc=nn.Linear(512,7)
 m.load_state_dict(d['state_dict'],strict=True);return m.float().eval()

def transform(train=False):
 a=[]
 if train:a=[T.RandomResizedCrop(48,scale=(.85,1.),ratio=(.9,1.1)),T.RandomHorizontalFlip(.5),T.RandomRotation(12)]
 return T.Compose(a+[T.ToTensor(),T.Normalize((.5,),(.5,))])
