"""Read official split ZIP without extraction; count SE-positive source masks.
This is a volume inventory, not the full overlap/control/contrast cohort audit.
"""
import io,zipfile,bisect,collections,json
from pathlib import Path
import numpy as np
from PIL import Image

import _pathfix  # noqa: F401
from src.utils import paths

class SplitReader(io.RawIOBase):
    def __init__(self,parts):
        self.parts=parts;self.starts=[0];self.pos=0
        for p in parts:self.starts.append(self.starts[-1]+p.stat().st_size)
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.starts[-1]+offset
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.starts[-1]-self.pos
        out=[]
        while n>0 and self.pos<self.starts[-1]:
            i=bisect.bisect_right(self.starts,self.pos)-1;take=min(n,self.starts[i+1]-self.pos)
            with self.parts[i].open('rb') as f:
                f.seek(self.pos-self.starts[i]);b=f.read(take)
            out.append(b);self.pos+=len(b);n-=len(b)
        return b''.join(out)

def main():
    out=paths.REPO_ROOT/'outputs/ddr_inventory';out.mkdir(parents=True,exist_ok=True)
    parts=sorted(paths.DDR_ARCHIVE_DIR.glob('DDR-dataset.zip.*'))
    assert len(parts)==10
    with zipfile.ZipFile(SplitReader(parts)) as z:
        prefix='DDR-dataset/lesion_segmentation/test/'
        names=[n for n in z.namelist() if n.startswith(prefix) and not n.endswith('/')]
        folders=collections.Counter(str(Path(n).parent).replace('\\','/') for n in names)
        print(json.dumps(dict(folders)),flush=True)
        se=[n for n in names if '/SE/' in n or '/se/' in n]
        assert len(se)==225,(len(se),names[:15])
        records=[]
        for n in se:
            a=np.array(Image.open(io.BytesIO(z.read(n))))
            records.append(dict(path=n,shape=list(a.shape),positive_pixels=int((a>0).sum()),positive=bool((a>0).any())))
        result=dict(archive_entries=len(z.namelist()),test_folder_counts=dict(folders),SE_masks=len(se),
                    SE_positive=sum(r['positive'] for r in records),mask_records=records,
                    validation='Central directory and all225 SE mask member CRCs read; pixel positivity counted',
                    still_pending=['all-image/all-GT archive CRC audit','image/GT geometry mapping','processed >=5px and control eligibility','contrast QC','training protected-set overlap'])
        (out/'official_DDR_inventory.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in result.items() if k!='mask_records'}),flush=True)

if __name__=='__main__':main()
