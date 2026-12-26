import ctypes as c,sys,os,struct
rt=c.CDLL('/usr/local/cuda/lib64/libcudart.so')
def run(f,*args):
    status=getattr(rt,f)(*args)
    if status: raise RuntimeError((f,status))
def test():
    size=16*1024*1024
    buf=c.c_void_p()
    run('cudaMalloc',c.byref(buf),c.c_size_t(size))
    dest=c.create_string_buffer(size)
    fails=0
    try:
        for name,raw in [('minus3.25',struct.pack('<f',-3.25)*(size//4)),('random1',os.urandom(size)),('random2',os.urandom(size)),('random3',os.urandom(size))]:
            src=c.create_string_buffer(raw,size)
            c.memmove(dest,src,size)
            assert dest.raw==raw
            run('cudaMemcpy',buf,src,c.c_size_t(size),1)
            run('cudaDeviceSynchronize')
            run('cudaMemcpy',dest,buf,c.c_size_t(size),2)
            out=dest.raw
            if out!=raw:
                fails+=1
                bad=[i for i,(a,b) in enumerate(zip(memoryview(raw).cast('I'),memoryview(out).cast('I'))) if a!=b]
                j=bad[0]*4
                print(name,'host=0 cuda_mismatches=',len(bad),'of',size//4,'example_word',bad[0],raw[j:j+4].hex(),out[j:j+4].hex(),flush=True)
            else: print(name,'host=0 cuda_mismatches=0',flush=True)
    finally:
        run('cudaFree',buf)
    print('CUDA_ROUNDTRIP', 'FAILED' if fails else 'OK',flush=True)
    return 1 if fails else 0
sys.exit(test())
