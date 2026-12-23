def build_bank():
    boxes=np.asarray([b[:-1] for b in geo if b[2]+b[7]>=1.1],dtype=float)
    # Generate disjoint route IDs and sector centers for each split.
    centers={"train":[(0,-23.5),(-23.5,0),(23.5,0),(0,23.5)],"val":[(-23.5,-23.5),(23.5,23.5)],"test":[(-23.5,23.5),(23.5,-23.5),(0,0)]}
    for n,(split,sites) in enumerate(centers.items()):
        poses=[]; starts=[]; minimum=[]; seeds=[]
        wanted={"train":512,"val":48,"test":100}[split]
        for i in range(wanted):
            seed=1930000+n*10000+i
            rng=np.random.default_rng(seed)
            for trial in range(160):
                speeds=np.repeat(rng.uniform(.6,.95,5),60)
                turns=[]; sg=rng.choice((-1,1))
                while len(turns)<300:
                    k=int(rng.integers(60,81))
                    turns.extend([sg*np.deg2rad(rng.uniform(20,100))/k]*k)
                    sg=-sg
                turns=np.asarray(turns[:300]); a=np.r_[0,turns.cumsum()]
                x=rng.uniform(-math.pi,math.pi); a+=x; mid=a[:-1]+turns/2
                scale=np.sinc(turns/(2*math.pi))
                xy=np.column_stack([np.r_[0,np.cumsum(np.cos(mid)*speeds*.05*scale)],np.r_[0,np.cumsum(np.sin(mid)*speeds*.05*scale)]])
                ref=xy-2*np.column_stack([np.cos(a),np.sin(a)])
                u=np.concatenate([xy,ref],axis=0)
                loc=np.asarray(sites[i%len(sites)])+rng.uniform(-1.5,1.5,2)
                shift=loc-(u.max(0)+u.min(0))/2
                points=u+shift
                if np.max(abs(points-loc))>7.5: continue
                clearance=distance(points,boxes)
                if clearance<1.35:continue
                amp=rng.uniform(.9,1.1)*rng.choice((-1,1))
                z=3+amp*np.sin(math.tau*np.arange(301)*.05/rng.uniform(10,14))
                p=(*points[301],a[0]+rng.uniform(-.10,.10),3.)
                path=np.column_stack([points[:301],a,z])
                if blocked(Pose(*p),Pose(*path[0])) or any(envelope(Pose(*q)) for q in path):continue
                poses.append(path);starts.append(p);minimum.append(clearance);seeds.append(seed)
                break
            else:raise RuntimeError((split,i))
        np.savez_compressed(ROOT/(split+".npz"),poses=poses,starts=starts,clearance=minimum,seeds=seeds)
        print(split,len(poses),min(minimum),flush=True)
