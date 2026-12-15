"""Local Chinese research figures, regenerated from the recorded result tables."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from .common import OUT

ink="#122f46"
blue="#255f9b"
green="#00786f"
rust="#ba4d29"
grey="#506778"
line="#d2dfe4"

def records(name,key):
    with (OUT/(name+".csv")).open(encoding="utf8") as f:
        return {row[key]:row for row in csv.DictReader(f)}


def theme():
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.family"]=["Noto Sans CJK SC","Microsoft YaHei","sans-serif"]
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":11,"text.color":ink,
                         "xtick.color":grey,"ytick.color":ink,"svg.fonttype":"path"})


def divider(fig,y):
    fig.add_artist(plt.Line2D([.04,.96],[y,y],transform=fig.transFigure,lw=1,color=line))


def axis(fig,rect,ticks,limits):
    a=fig.add_axes(rect)
    a.set_xlim(*limits)
    a.set_xticks(ticks)
    a.grid(axis="x",color=line,lw=.8,zorder=0)
    a.tick_params(length=0,pad=8,labelsize=10)
    for s in a.spines.values():
        s.set_visible(False)
    return a


def point(a,y,row,c):
    v,l,h=(float(row[k]) for k in ("mean","low","high"))
    a.errorbar(v,y,xerr=[[v-l],[h-v]],color=c,marker="o",ms=6,lw=2,capsize=4,zorder=4)
    return v


def main():
    theme()
    s=records("structure","measure")
    c=records("contrasts","name")
    p=records("posthoc","contrast")
    fig=plt.figure(figsize=(12.5,7.45),facecolor="white")
    f=fig.text
    f(.04,.936,"V6.1     /     四个细胞系     ·     620 条历史开发扰动     ·     每个目标 20 条观测",color=green,fontsize=11)
    f(.04,.858,"能找到可重复的变化，逐个调整方向却让误差增大",fontsize=22,weight="bold")
    divider(fig,.81)
    f(.04,.753,"01    哪些变化能在另两份细胞中重复？",fontsize=14,weight="bold")
    f(.54,.753,"02    增加校正后，预测更准了吗？",fontsize=14,weight="bold")
    f(.04,.701,"同一筛选中可重复信号的覆盖率（%）",color=grey)
    f(.54,.701,"相对关闭校正的误差改善，正值更好",color=grey)
    a=axis(fig,[.164,.268,.277,.384],[0,10,20,30,40],(-1,46))
    a.set_ylim(-.5,5.5)
    a.set_yticks([5,4,3,1.8,.8,-.2])
    a.set_yticklabels(["前 50 个基因","前 200 个基因","前 1,000 个基因","前 4 个方向","前 16 个方向","前 64 个方向"])
    for y,k in zip((5,4,3,1.8,.8,-.2),("genes50","genes200","genes1000","pc4","pc16","pc64")):
        col=blue if k.startswith("genes") else green
        v=point(a,y,s[k],col)
        a.text(1.025,y,f"{v:.1f}%",transform=a.get_yaxis_transform(),va="center",color=col,fontsize=10,weight="bold")
    a.axhline(2.4,color=line,ls="--")
    b=axis(fig,[.669,.268,.247,.384],[-.8,-.6,-.4,-.2,0,.2],(-.86,.29))
    b.set_ylim(-.5,5.5)
    b.set_yticks([5,4,3,2,.8,-.2])
    b.set_yticklabels(["不缩小","统一系数","逐方向（主）","2 倍惩罚","50 倍惩罚","50 倍等幅¹"])
    b.axvline(0,color=ink,lw=1.1)
    b.axhline(1.4,color=line,ls="--")
    for y,row in zip((5,4,3,2,.8,-.2),[c[k+"_vs_off"] for k in ("full","scalar","select","asym2","asym50")]+[p["equal"]]):
        col=rust if float(row["high"])<0 else (green if float(row["low"])>0 else grey)
        v=point(b,y,row,col)
        b.text(1.017,y,f"{v:+.3f}",transform=b.get_yaxis_transform(),va="center",color=col,fontsize=10,weight="bold")
    f(.04,.16,"基因由一份实测挑选。方向从源训练集提取。",color=grey,fontsize=10)
    f(.04,.112,"一个方向可包含许多基因，两种数量不可直接比较。",color=grey,fontsize=10)
    f(.54,.16,"¹ 事后对照保留原方向，匹配每条修正的长度。",color=grey,fontsize=10)
    f(.54,.112,"其前 50 名命中率比 V4 低 0.64 个百分点。",color=grey,fontsize=10)
    divider(fig,.077)
    f(.04,.027,"横线为条件 95% 区间。右图把 V6 的零剩余预测误差定为 100。两图单位不同。",color=grey,fontsize=10)
    fig.savefig(OUT/"finding.png",dpi=160)
    plt.close(fig)
    architecture()


def architecture():
    fig=plt.figure(figsize=(12.5,4.7),facecolor="white")
    f=fig.text
    f(.035,.88,"每个目标单独拟合，最后才把两个目标放在一起计分",fontsize=18,weight="bold")
    def box(x,y,w,h,title,sub,c,bg):
        fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.009,rounding_size=0.012",
                       facecolor=bg,edgecolor="none",transform=fig.transFigure,zorder=0))
        f(x+.012,y+h-.083,title,fontsize=12,weight="bold",color=c)
        f(x+.012,y+.04,sub,fontsize=10,color=ink,linespacing=1.6)
    def arrow(x,y):
        f(x,y,"→",fontsize=21,color=grey,ha="center",va="center")
    box(.04,.5,.26,.27,"两种来源与目标对照","源训练矩阵   496 × 6,642\n查询只读源响应与目标对照",blue,"#eaf2fb")
    box(.366,.5,.26,.27,"固定共同预测","基础表达与共同变化模式\n加上目标的平均偏差，得到基线 B",blue,"#eaf2fb")
    box(.69,.5,.265,.27,"预测完整表达变化","B 加上选定的修正，输出 6,642 维\n关闭校正时只输出 B",green,"#e4f3ef")
    arrow(.333,.64)
    arrow(.658,.64)
    box(.04,.145,.26,.255,"20 条已知配对","各目标只读自己的 20 条实测\n投到 16 个源方向，得到 20 × 16",blue,"#eaf2fb")
    box(.366,.145,.26,.255,"只在这 20 条内模拟考试","每次用 19 条预估余下 1 条\n得到 20 组方向预测与偏差",green,"#e4f3ef")
    box(.69,.145,.265,.255,"计算修正量","用 20 条拟合 16 × 16 岭回归\n按留一结果给每个方向一个系数",green,"#e4f3ef")
    arrow(.333,.275)
    arrow(.658,.275)
    f(.824,.44,"↑",fontsize=21,color=green,ha="center",va="center")
    f(.04,.043,"16 个方向由两源训练行确定。模型拟合不读取目标查询结果。三份细胞的结构诊断在拟合前单独完成。",fontsize=10,color=grey)
    fig.savefig(OUT/"architecture.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()