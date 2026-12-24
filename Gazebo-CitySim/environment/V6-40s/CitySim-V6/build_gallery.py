"""Check the matched validation results, then publish an offline video index."""
from pathlib import Path
import csv, json, hashlib, shutil, subprocess, sys
from collections import Counter
import numpy as np
root=Path(__file__).resolve().parent
out=root/"videos"
out.mkdir(exist_ok=True)
modes={"corner_R":"右绕","corner_L":"左绕","U_R":"右掉头","U_L":"左掉头","building_R":"右转","building_L":"左转"}
kinds={"law_office":"办公楼","salon":"理发店","thrift_shop":"商店"}
def dump(x):
    return json.dumps(x,ensure_ascii=False)
def hashfile(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def checkvideo(path,n):
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=nb_frames,width,height,r_frame_rate,codec_name","-of","json",str(path)]))
    s,=probe["streams"]
    assert s["width"]==1600 and s["height"]==900 and s["r_frame_rate"]=="20/1" and s["codec_name"]=="h264"
    assert int(s["nb_frames"])==n,(path,n,s)
def join(slug,ids):
    file=out/(slug+".mp4")
    lst=out/(slug+".txt")
    chunks=[]
    for i in ids:
        segment=root/"scratch/films"/f"v{i}/clip.mp4"
        if not segment.exists():
            # Reuse an exported full movie on another machine.
            segment=root/"scratch"/f"clip-{i}.mp4"
            segment.parent.mkdir(exist_ok=True)
            meta=json.loads((out/f"V6-{i:02d}.json").read_text())
            subprocess.run(["ffmpeg","-v","error","-nostdin","-y","-i",str(out/f"V6-{i:02d}.mp4"),"-ss",str((meta["frames"]-100)/20),"-frames:v","124","-c:v","libx264","-threads","2","-pix_fmt","yuv420p","-an",str(segment)],check=True)
        chunks.append("file '"+str(segment)+"'\n")
    lst.write_text("".join(chunks))
    subprocess.run(["ffmpeg","-loglevel","error","-nostdin","-y","-f","concat","-safe","0","-i",str(lst),"-c","copy","-movflags","+faststart",str(file)],check=True)
    lst.unlink()
    checkvideo(file,len(ids)*124)
    print(file.name,ids,flush=True)
    return file.name

def build():
    entries=[]
    bank=hashfile(root/"routes/val.npz")
    mdl=json.loads((root/"runs/check/check.json").read_text())["model"]
    for i in range(32):
        f,=root.glob(f"runs/frozen?/{i}.json")
        s,=root.glob(f"runs/safe?/{i}.json")
        d,r=[json.loads(path.read_text()) for path in [f,s]]
        a,b=[np.load(path.with_suffix(".npz"))["rows"] for path in [f,s]]
        assert d["bank"]==r["bank"]==bank and d["object_name"]==r["object_name"]
        assert (f.parent/"model.sha256").read_text().strip()==mdl and d["policy"]=="frozen"
        assert r["policy"]=="witness" and r["success"] and r["steps"]==r["valid"]==800 and not r["collision"]
        assert len(a)==d["steps"] and int(a[:,8].sum())==d["valid"] and len(b)==800 and b[:,8].all()
        assert abs(a[:,[4,5,7]]-b[:len(a),[4,5,7]]).max()<1e-5
        wall=d["mode"].startswith("building")
        area="建筑" if wall else "路灯"
        kind=kinds[d["object_name"].rsplit("_",1)[0]] if wall else "路灯"
        mode=modes[d["mode"]]
        hit=d["collision"]
        time=len(a)/20 if hit else None
        part=""
        file=""
        tag=""
        desc=""
        if hit:
            assert not d["success"] and d["focus_hit"] and a[-1,19]==-5
            assert d["at_turn"]==(d["turn"][0]<=len(a)<=d["turn"][1])
            name=f"V6-{i:02d}"
            meta=json.loads((out/(name+".json")).read_text())
            assert meta["model"]==mdl and meta["bank"]==bank and meta["max_camera_delta_ns"]==0
            assert d["labels"]==meta["labels"] and meta["frames"]==len(a)
            assert any(d["object_name"] in (x.split("::")[-1],y.split("::")[-1]) for _,x,y in d["labels"])
            links=sorted(set(x.split("::")[1] for _,a1,b1 in d["labels"] for x in (a1,b1) if x.startswith("pursuer::")))
            part="机身" if "chassis" in links else "旋翼"
            tag=meta["contact"]
            file=name+".mp4"
            checkvideo(out/file,len(a)+224)
            desc=f'第 {time:.2f} 秒接触{kind}，两机三维距离 {a[-1,11]:.2f} 米。'+("接触时目标中心仍可见。" if bool(a[-1,9]) else "接触时目标中心视线被遮挡。" if bool(a[-1,10]) else "接触时目标中心已离开视场。")
            if len(links)>1:desc+="接触记录同时包含机身和旋翼。"
            desc+="同路线参考机有效跟踪 800 / 800 步。"
        title=f"{i:02d}　{kind}{mode}　{tag}"
        entries.append(dict(id=i,mode=d["mode"],site=d["site"],object=d["object_name"],kind=kind,area=area,part=part,
            contact=tag,link=",".join(links) if hit else "",collision=hit,success=d["success"],in_turn=d["at_turn"],
            valid=d["valid"],occluded_steps=d["occluded"],visible_at_end=bool(a[-1,9]),distance_m=round(a[-1,11],3),
            start_s=d["turn"][0]/20,end_s=d["turn"][1]/20,time=time,reference_valid=r["valid"],
            reference_min_gap_m=round(b[:,12].min(),4),title=title,desc=desc,file=file,tags=[area,part,mode,"掉头" if "掉头" in mode else "", "复合接触" if hit and len(links)>1 else ""]))
    with (out/"paired.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=[k for k in entries[0] if k not in ("tags","title","desc")],extrasaction="ignore")
        w.writeheader()
        w.writerows(entries)
    clips=[e for e in entries if e["collision"]]
    building=[e["id"] for e in clips if e["area"]=="建筑"]
    lamp=[e["id"] for e in clips if e["area"]=="路灯"]
    seen=set()
    short=[]
    # Preserve each direction for each class of obstacle, plus uncommon contact types.
    for i in [18,17,16,27,0,1,2,3,12,8]+building+lamp:
        e=entries[i]
        if not e["collision"]:continue
        keys=(e["mode"],(e["kind"],e["part"]))
        if any(k not in seen for k in keys):
            short.append(i)
            seen.update(keys)
    lists=[]
    for name,label,ids in [("V6-highlights","典型案例",short),("V6-buildings","全部建筑",building),("V6-lamps","全部路灯",lamp),("V6-all","全部碰撞",building+lamp)]:
        file=join(name,ids)
        lists.append(dict(title=f"{label} · {len(ids)} 局",file=file,ids=ids,desc=f"共 {len(ids)*6.2:.1f} 秒。每段展示碰撞前 5 秒和 1.2 秒定格。点击路线可看完整飞行过程和末段慢放。"))
    html=(root/"index_template.html").read_text().replace("COUNT_HERE",str(len(clips))).replace("DATA_HERE",dump(entries)).replace("PLAYLISTS_HERE",dump(lists))
    (out/"index.html").write_text(html)
    summary=dict(episodes=32,impacts=len(clips),buildings=len(building),lamps=len(lamp),inside=sum(e["in_turn"] for e in clips),visible=sum(e["visible_at_end"] for e in clips),
                  contacts=dict(Counter(e["contact"] for e in clips)),types=dict(Counter(e["kind"] for e in clips)),
                  success=sum(e["success"] for e in entries),playlists=lists)
    print(dump(summary))
    (out/"results.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (out/"VIDEO_SHA256").write_text("".join(f"{hashfile(p)}  {p.name}\n" for p in sorted(out.glob("*")) if p.name!="VIDEO_SHA256"))
if __name__=="__main__": build()
