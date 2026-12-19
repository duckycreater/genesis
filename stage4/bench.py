"""GPU inference with versioned final weights. Window lengths refer to prefill."""
from .transfer import load,torch,pd,sys,Path,time,json,git,np
from stage3.study import timing
from .study import products
from .relations import edges

def size(state):
    if torch.is_tensor(state):return state.numel()*state.element_size()
    return sum(map(size,state))

def step_ops(m,c,k,t):
    width=c['d']
    mac=width*c['vocab']
    for layer in m.blocks:
        mac+=sum(v.numel() for v in layer.parameters() if v.ndim==2)
        if k=='B01':mac+=2*(t+1)*width
        if k=='Hard':mac+=8*(width+1)*2
        if k=='A':mac+=width
        if k in ['Route','Random','Uniform']:mac+=3*width
        if k=='Random':mac+=3*width
    return 2*mac

@torch.no_grad()
def run(root):
    start=time.perf_counter()
    torch.manual_seed(113)
    out=[]
    for folder in ['mixed','language']:
        for k in ['B01','A','Hard','Follow','Random','Route']:
            net,r=load(root.parent/folder/(k+'-503.json'))
            c=r['config']
            for dtype in [torch.float32,torch.float16,torch.bfloat16]:
                if dtype!=torch.float32 and k not in ('B01','Route'):continue
                net=load(root.parent/folder/(k+'-503.json'))[0].to(device='cuda',dtype=dtype)
                for batch,t in [(1,16),(1,64),(1,256),(16,64)]:
                    x=(torch.arange(t,device='cuda')%11+1).repeat(batch,1)
                    def pre():return net(x,last=True)
                    v,s=pre()
                    def step():return net.step(x[:,0],s)
                    y=step()[0]
                    direct=net(torch.cat([x,x[:,:1]],1),last=True)[0][:,0]
                    assert v.isfinite().all() and y.isfinite().all()
                    gap=float((y-direct).abs().max())
                    if dtype==torch.float32:torch.testing.assert_close(y,direct,atol=1e-5,rtol=1e-4)
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    a=timing(pre,4,20)
                    b=timing(step,4,20)
                    out.append(dict(kind=k,d=c['d'],dtype=str(dtype),batch=batch,length=t,
                        state_bytes=size(s),param_bytes=size(net.state_dict().values()),gap=gap,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                        prefill_ms=a[0],decode_ms=b[0],p95_ms=b[1],tokens_s=1000*batch/b[0],
                        forward_products=products(net,dict(c,context=t,batch=batch),k,True)//3,
                        step_products=step_ops(net,c,k,t)*batch))
            print(folder,k,round(time.perf_counter()-start,1),flush=True)
            pd.DataFrame(out).to_csv(root/'inference.csv',index=False)
    x=torch.ones(1,64,device='cuda',dtype=torch.long);v=x>0;r=x<0
    # Approximate the cost floor of a tiny eager dispatch, separate from an isolated launch time.
    def bench(fn):
        for _ in range(20):fn()
        torch.cuda.synchronize()
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();t=time.perf_counter()
        for _ in range(200):fn()
        host=time.perf_counter()-t;b.record();b.synchronize()
        return dict(host_us=host*5000,gpu_interval_us=a.elapsed_time(b)*5)
    arms={'tiny':bench(lambda:x[:,:1].add_(0)),'edges':bench(lambda:edges(x,v,r,64))}
    (root/'meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-start,revision=git(),dispatch=arms)))
if __name__=='__main__':run(Path(sys.argv[1]))
