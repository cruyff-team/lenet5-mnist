import numpy as np,sys,torch,torchvision
def load(p):
    d=open(p,'rb').read(); parts=d.split(b'\n',3); w,h=map(int,parts[1].split())
    return np.frombuffer(parts[3],np.uint8)[:w*h].reshape(h,w)
a=load(sys.argv[1]); y0,y1,x0,x1=map(int,sys.argv[3:7])
c=torch.from_numpy(a[y0:y1,x0:x1].copy())[None]
torchvision.io.write_png(c,sys.argv[2])
