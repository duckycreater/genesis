"""Time deployed dense path, scan, layout, routing and graph capture separately."""
from .study import torch,sys,Path,json,git,time,timing,F
from .probes import loaded
import pandas as pd,traceback,importlib.util

@torch.no_grad()
def main(root):
    device='cuda'
    start=time.perf_counter()
    data=[];status=[]
    for name in ['B01','A','Delay','Soft','Hard']:
        net,r=loaded(root.parent/'language'/(name+'-401.json'))
        net=net.cuda()
        torch.manual_seed(3081)
        a=torch.randint(8192,(20,64),device=device)
        x=net.embed(a);v=a>=0;reset=~v
        layer=net.blocks[0].mix
        def record(label,fn,warm=10,count=50):
            torch.cuda.synchronize()
            init=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            med,p95=timing(fn,warm,count)
            data.append(dict(kind=name,operation=label,p50=med,p95=p95,extra_alloc=torch.cuda.max_memory_allocated()-init))
        record('batch20',lambda:net(a))
        record('mixer',lambda:layer(x,v,reset,None,name=='B01'))
        if name in ('Soft','Hard','Delay'):
            record('serial',lambda:layer(x,v,reset,None,True),3,12)
            record('dense',lambda:layer.dense(x,None))
            z=layer.project(x)
            pieces=[layer.project.weight[:64],layer.project.weight[64:128]]
            if name!='Delay':pieces.append(layer.project.weight[128:])
            def separate():return torch.cat([F.linear(x,w) for w in pieces],-1)
            torch.testing.assert_close(separate(),z)
            record('fused_project',lambda:layer.project(x))
            record('split_project',separate)
            if name!='Delay':
                record('route',lambda:layer.address(z[...,128:]))
                y=torch.randn(20,64,8,65,device=device)
                record('time_second',lambda:y.cumsum(1))
                last=y.movedim(1,-1).contiguous()
                record('time_last',lambda:last.cumsum(-1))
                record('move_and_return',lambda:y.movedim(1,-1).contiguous().cumsum(-1).movedim(-1,1).contiguous())
                try:
                    tick=time.perf_counter()
                    compiled=torch.compile(layer.dense,backend='eager',fullgraph=True)
                    expected=layer.dense(x,None)
                    torch.testing.assert_close(expected,compiled(x,None))
                    status.append(dict(kind=name,graph='dense eager fullgraph',seconds=time.perf_counter()-tick,ok=True))
                    record('captured_eager',lambda:compiled(x,None))
                except Exception:
                    status.append(dict(kind=name,graph='dense eager fullgraph',seconds=time.perf_counter()-tick,ok=False,error=traceback.format_exc()))
        print(name,len(data),flush=True)
        pd.DataFrame(data).to_csv(root/'timing.csv',index=False)
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git(),
        triton=importlib.util.find_spec('triton') is not None,capture=status),indent=1))
if __name__=='__main__':main(Path(sys.argv[1]))
