"""V6.2 report figures reconstructed from CSV summaries."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from v61.plot import theme,divider,point,axis,ink,blue,green,rust,grey,line
from .common import OUT,read_table


def box(fig,x,y,w,h,c):
    fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.003,rounding_size=.009",
                                  linewidth=0,facecolor=c,transform=fig.transFigure))


def main():
    theme()
    data={r["method"]:r for r in read_table("full")}
    compare={r["name"]:r for r in read_table("contrasts")}
    fig=plt.figure(figsize=(12.4,7.05),facecolor="white")
    f=fig.text
    f(.042,.933,"V6.2     /     四种细胞系     ·     620 条开发扰动     ·     每个目标 20 条配对观测",color=green,fontsize=11)
    f(.042,.855,"保留基础预测的方向，有助于找回变化最大的基因",weight="bold",fontsize=22)
    divider(fig,.81)
    f(.042,.749,"01    把方向和幅度分开看",fontsize=15,weight="bold")
    f(.526,.749,"02    每条查询单独定幅有帮助吗？",fontsize=15,weight="bold")
    f(.042,.693,"表中为前 50 名命中率，越高越好",color=grey)
    f(.526,.693,"主模型相对各对照的剩余误差改善，正值更好",color=grey)
    for j,txt in enumerate(("原长度 E","收缩后长度 P")):
        f(.24+j*.15,.596,txt,ha="center",color=grey,fontsize=11)
    for i,row in enumerate((("expr","e_dir_p_len"),("p_dir_e_len","proj"))):
        y=.43-.15*i
        f(.043,y+.055,("原方向 E","收缩后方向 P")[i],va="center",fontsize=11)
        for j,k in enumerate(row):
            x=.17+j*.15
            box(fig,x,y,.14,.114,("#e1f3ed","#eef2f6")[i])
            f(x+.07,y+.057,f"{100*float(data[k]['top']):.2f}%",va="center",ha="center",
              fontsize=17,weight="bold",color=(green,ink)[i])
    a=axis(fig,[.656,.277,.249,.37],[-.1,0,.1,.2,.3,.4],(-.125,.492))
    a.set_ylim(-.4,5.45)
    a.axvline(0,lw=1.1,c=ink)
    a.set_yticks([5,4,3,2,1,0])
    a.set_yticklabels(["关闭校正 E","随机错配","相近幅度错配","错配预测均值","按清单定幅","固定 40%"])
    for y,k in zip((5,4,3,2,1,0),("expr","wrong","matched","meanwrong","pooled","fixed40")):
        r=compare["length_vs_"+k]
        c=green if float(r["low"])>0 else rust if float(r["high"])<0 else grey
        v=point(a,y,r,c)
        a.text(1.03,y,f"{v:+.3f}",transform=a.get_yaxis_transform(),va="center",color=c,fontsize=10,weight="bold")
    a.axhline(1.5,color=line,ls="--")
    f(.042,.165,"按列比较，换成 P 方向后命中率分别下降",color=grey,fontsize=10.5)
    f(.042,.115,"0.98 和 1.19 个百分点，六种组合方向一致。",color=grey,fontsize=10.5)
    f(.526,.165,"20 条配对观测带来收益。逐条估算修正幅度",color=grey,fontsize=10.5)
    f(.526,.115,"仍落后于固定保留 40% 的简单对照。",color=grey,fontsize=10.5)
    divider(fig,.076)
    f(.042,.027,"E 使用目标基础表达，P 额外做共同模式收缩。横线为条件 95% 区间，V6 的零剩余预测误差定为 100。",color=grey,fontsize=10)
    fig.savefig(OUT/"finding.png",dpi=150)
    plt.close(fig)

    fig=plt.figure(figsize=(12.4,4.75),facecolor="white")
    f=fig.text
    f(.04,.875,"两步预测，先保留基础响应，再做小幅修正",fontsize=19,weight="bold")
    def node(x,y,title,sub,shade):
        box(fig,x,y,.266,.251,shade)
        f(x+.014,y+.162,title,fontsize=12,weight="bold")
        f(x+.014,y+.043,sub,fontsize=10,linespacing=1.6)
    for x in (.336,.663):
        for y in (.638,.292):
            f(x,y,"→",ha="center",va="center",fontsize=20,color=grey)
    f(.827,.462,"↑",ha="center",va="center",fontsize=20,color=green)
    node(.04,.513,"两个来源的响应","每个查询各 6,642 维\n按来源相似度与观测数加权","#eaf2fb")
    node(.368,.513,"保留原方向的基础预测 E","结合目标基础表达调节\n再加 20 条观测的平均偏差","#eaf2fb")
    node(.695,.513,"输出 6,642 个平均变化","基础预测 E 加缩小后的修正\n关闭校正时直接保留 E","#e1f3ed")
    node(.04,.166,"来源训练与目标支持","用 496 条来源训练题提取 16 个方向\n每个目标单独提供 20 条观测","#eaf2fb")
    node(.368,.166,"计算新增修正","在 16 维中拟合带截距的岭回归\n只取偏离均值的部分","#e1f3ed")
    node(.695,.166,"只改变修正量的长度","主模型用留一预测估计保留比例\n简单对照固定保留 40%","#e1f3ed")
    f(.04,.054,"两目标各自独立预测，评分时才合并。基础预测不做共同模式收缩，新增修正仍在低维空间中学习。",color=grey,fontsize=10)
    fig.savefig(OUT/"architecture.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()