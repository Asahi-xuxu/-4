"""Local eight-branch research inference. No training, tuning, test-set enumeration or deployment."""
from .common import *
import argparse,importlib.util,gc

class EightBranchFER:
 def __init__(self,config=None,device=None):
  self.config_path=(Path(config) if config else R/'eight_branch.json').resolve()
  self.cfg=json.loads(self.config_path.read_text(encoding='utf8'))
  package_root=self.config_path.parent
  for member in self.cfg['members']:
   member['checkpoint']=str((package_root/member['checkpoint']).resolve())
  self.cfg['formal_root']=str((package_root/self.cfg['formal_root']).resolve())
  self.cfg['ddam_upstream']=str((package_root/self.cfg['ddam_upstream']).resolve())
  self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
  assert self.cfg['classes']==C and abs(sum(self.cfg['weights_eight'].values())-1)<1e-12
  # Fail on missing/changed members; never silently turn eight into fewer branches.
  for r in self.cfg['members']:
   assert Path(r['checkpoint']).is_file(),r['name'];assert sha(r['checkpoint'])==r['sha256'],r['name']
  from . import fusion_fer2013
  self.core=fusion_fer2013
  assert self.core.CLASSES==C
  self.gray_tf=transform(False)
  self.rgb_tf=T.Compose([T.Resize((224,224),interpolation=T.InterpolationMode.BILINEAR),T.ToTensor()])
  self.ddam_tf=T.Compose([T.Resize((112,112),interpolation=T.InterpolationMode.BILINEAR,antialias=True),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])

 @torch.inference_mode()
 def predict_proba(self,images,mode='eight',return_branches=False):
  assert mode in ['eight','six','formal']
  if not images:return (torch.empty(0,7),{}) if return_branches else torch.empty(0,7)
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  faces=[im.convert('L').resize((48,48),Image.Resampling.BILINEAR) for im in images]
  gray=torch.stack([self.gray_tf(im) for im in faces]).to(self.device)
  parts={}
  active={'eight':set(r['name'] for r in self.cfg['members']),
   'six':{'resnet34','cnn_noweight','cnn_weighted','efficientnet_b0','yolo','ddamfnpp'},
   'formal':{'resnet34','cnn_noweight','cnn_weighted','efficientnet_b0','yolo'}}[mode]
  for r in self.cfg['members']:
   name=r['name']
   if name not in active:continue
   if name in ['resnet34','cnn_noweight','cnn_weighted','efficientnet_b0']:
    model=self.core.build_legacy(name,device=self.device,checkpoint=r['checkpoint'])
    logits=torch.stack([model(v) for v in self.core.views(gray)]).mean(0)
   elif name=='yolo':
    from ultralytics import YOLO
    model=YOLO(r['checkpoint']).model.float().to(self.device).eval()
    x=torch.stack([self.rgb_tf(im.convert('RGB')) for im in faces]).to(self.device)
    logits=model(x)[1].double()/2
   elif name=='ddamfnpp':
    from .ddam.networks.DDAM import DDAMNet
    model=DDAMNet(num_class=7,num_head=2,pretrained=False)
    d=torch.load(r['checkpoint'],map_location='cpu',weights_only=False);model.load_state_dict(d['model_state_dict'],strict=True);del d
    model=model.float().to(self.device).eval()
    x=torch.stack([self.ddam_tf(im.convert('RGB')) for im in faces]).to(self.device)
    logits=model(x)[0][:,[6,5,4,1,2,3,0]].double()/self.cfg['ddam_temperature']
   else:
    model=build_trained(r['checkpoint']).to(self.device).eval()
    logits=torch.stack([model(v) for v in self.core.views(gray)]).mean(0)
   assert torch.isfinite(logits).all();parts[name]=logits.double().softmax(1).cpu()
   del model,logits
   if 'x' in locals():del x
   gc.collect()
   if self.device.type=='cuda':torch.cuda.empty_cache()
  weights=self.cfg['weights_'+mode]
  out=sum(weights[n]*parts[n] for n in weights)
  assert out.shape==(len(images),7) and torch.allclose(out.sum(1),torch.ones(len(images),dtype=out.dtype),atol=1e-6)
  return (out,parts) if return_branches else out

 def predict(self,images,mode='eight'):
  p=self.predict_proba(images,mode)
  return [{'class_id':int(v.argmax()),'emotion':C[int(v.argmax())],'confidence':float(v.max()),
    'probabilities':{c:float(v[j]) for j,c in enumerate(C)},'mode':mode,'status':'research_candidate_not_deployed'} for v in p]

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--image',type=Path,required=True);ap.add_argument('--device',default=None)
 ap.add_argument('--mode',choices=['eight','six','formal'],default='eight');ap.add_argument('--out',type=Path)
 args=ap.parse_args();torch.set_num_threads(2)
 with Image.open(args.image) as im:result=EightBranchFER(device=args.device).predict([im.copy()],args.mode)[0]
 text=json.dumps(result,ensure_ascii=False,indent=2);print(text)
 if args.out:args.out.write_text(text,encoding='utf8')
