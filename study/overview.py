"""Plot the half-budget GSM8K comparisons in Table 1."""
import json
from build import plt, label, OUT, INK, GRAY, RULE
page = (OUT.parent/"docs/index.html").read_text()
records = json.loads(page.split('id="records" type="application/json">')[1].split("<")[0])
rows = [v for v in records if v["dataset"]=="GSM8K" and v["budget"]=="0.50×"
        and v["policy"]=="online" and v["feasible"]]
assert [r["axis"] for r in rows] == ["flops_prefix_cached","kinetics_eflops","measured_usd_two_stage"]
blue = "#304cad"
fig = plt.figure(figsize=(12,5))
label(fig,.035,.94,"CascadeFit",26,INK,True)
label(fig,.965,.918,"QWEN2.5   /   1.5B → 7B",13,blue,True,"right")
label(fig,.035,.814,"How much does routing gain over a static mix? The answer depends on the cost model.",15,GRAY)
ax = fig.add_axes([.235,.244,.570,.439])
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=10,labelsize=12)
ax.grid(axis="x",color=RULE,linewidth=.65)
ax.axvline(0,color=INK,lw=1.45)
for y,r in zip([2,1,0],rows):
    c = blue if r["lo"]>0 else GRAY
    ax.plot([r["lo"],r["hi"]],[y,y],color=c,lw=3)
    ax.scatter(r["gain"],y,s=130,c=c,zorder=3,edgecolor="white")
    ax.text(5.45,y,f'{r["gain"]:+.2f} pp',va="center",size=15,weight="bold",color=c)
ax.set(xlim=(-4,5),ylim=(-.47,2.47),xticks=range(-4,6))
ax.set_yticks([2,1,0],["Cached FLOPs","Kinetics eFLOPs","Two-stage USD"])
label(fig,.035,.098,"GSM8K   /   1,319 questions   /   0.50× target   /   95% paired intervals   /   USD estimated from throughput",12,GRAY)
fig.savefig(OUT/"overview.png",dpi=160)
