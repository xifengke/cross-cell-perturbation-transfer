"""Render the main contrasts and post hoc decomposition with no network assets."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from .protocol import RESULT,read

INK = "#14363e"
GREEN = "#096d61"
RUST = "#ae4c27"
MID = "#526b71"
GREY = "#dce6e3"


def rows(name):
    with (RESULT/(name+".csv")).open(encoding="utf8") as file:
        return list(csv.DictReader(file))


def main():
    zh = Path("C:/Windows/Fonts/msyh.ttc")
    if zh.is_file():
        font_manager.fontManager.addfont(zh)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=zh).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC","Microsoft YaHei","sans-serif"]
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":11,"text.color":INK,
                         "xtick.color":MID,"ytick.color":INK,"svg.fonttype":"path"})
    fig = plt.figure(figsize=(12,7.9),facecolor="white")
    fig.text(.045,.941,"V6    /    双目标内部验证      •      620 条开发扰动      /      每个目标 20 条观测",fontsize=11,color=GREEN)
    fig.text(.045,.875,"A2 比错配更准，但两种校正都没赢过关闭校正",fontsize=22,weight="bold")
    fig.text(.045,.824,"把关闭校正时的剩余双差平方误差定为 100。左图为比较对象的误差减去候选误差，正值代表改善。",color=MID)
    fig.add_artist(plt.Line2D([.045,.955],[.79,.79],transform=fig.transFigure,lw=1,color=GREY))
    fig.text(.045,.737,"01    正确配对带来了什么？",weight="bold",fontsize=14)
    fig.text(.565,.737,"02    校正为什么失分？",weight="bold",fontsize=14)
    fig.text(.045,.692,"点为平均改善，横线为 95% 条件区间",fontsize=10,color=MID)
    fig.text(.565,.692,"事后拆解，方向贡献减去幅度代价得到净改善",fontsize=10,color=MID)
    left = fig.add_axes([.185,.273,.325,.362])
    right = fig.add_axes([.635,.273,.31,.362])
    for ax in (left,right):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0,pad=9,labelsize=10)
        ax.grid(axis="x",color=GREY,lw=.7)
        ax.set_axisbelow(True)
        ax.axvline(0,color=MID,lw=1.1)
    c = {r["comparison"]:r for r in rows("comparisons")}
    scale = 100/read(RESULT/"run.json")["null_mse"]
    ticks = []
    for i,k in enumerate(("n20_a1_vs_zero","n20_a1_vs_wrong","n20_a2_vs_zero","n20_a2_vs_wrong")):
        mid,lo,hi = [float(c[k][m])*scale for m in ("mean","low","high")]
        y = (3.2,2.3,1.1,.2)[i]
        color = GREEN if mid>0 else RUST
        left.errorbar(mid,y,xerr=[[mid-lo],[hi-mid]],fmt="o",ms=7,capsize=4,color=color,lw=1.8)
        left.text(mid,y+.18,f"{mid:+.3f}",color=color,ha="center",fontsize=11,weight="bold")
        ticks.append(y)
    left.set(ylim=(-.27,3.88),yticks=ticks,yticklabels=["A1 对关闭校正","A1 对错配","A2 对关闭校正","A2 对错配"],
             xlim=(-.425,.365),xticks=[-.4,-.2,0,.2])
    left.axhline(1.7,color=GREY,lw=1)
    right.set(ylim=(-.27,3.88),yticks=ticks,yticklabels=["A1 方向","幅度代价","A2 方向","幅度代价"],
              xlim=(-.565,.451),xticks=[-.4,-.2,0,.2,.4])
    right.axhline(1.7,color=GREY,lw=1)
    data = {(x["model"],x["term"]):x for x in rows("decomposition")}
    for j,y in enumerate(ticks):
        key = ("a1" if j<2 else "a2","size_norm2" if j%2 else "alignment_2dot")
        value = float(data[key]["mean"])*(-1 if j%2 else 1)
        color = RUST if j%2 else GREEN
        right.barh(y,value,height=.28,color=color)
        right.text(value/2 if abs(value)>.15 else .115,y,f"{value:+.3f}",va="center",ha="center",
                   color="white" if abs(value)>.15 else color,fontsize=10,weight="bold")
    fig.text(.045,.178,"A1 仅允许 4 个方向各自缩放。A2 允许 4 个方向相互转换。两者均先减去源响应和目标均值能解释的部分。",fontsize=10)
    fig.text(.045,.13,"方向贡献为两倍内积，幅度代价为预测向量的平方长度。两项均按有效基因数平均，右图把代价画成负值。",fontsize=10)
    fig.text(.045,.066,"数据来自 6 个目标组合、10 份支持清单和 3 次对照轮换。重抽 5,000 次。结论仅适用于本次内部验证。",fontsize=9.7,color=MID)
    fig.savefig(RESULT/"finding.png",dpi=165)
    fig.savefig(RESULT/"finding.svg",metadata={"Date":None})
    plt.close(fig)


if __name__=="__main__":
    main()
