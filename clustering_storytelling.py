"""Render the final English Quotes storytelling collection from cached analysis tables."""

from collections import Counter
from html import escape
from pathlib import Path
import re
from textwrap import fill, shorten
from unicodedata import normalize

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from wordcloud import WordCloud

from clustering_experiments import source_receipt, table
from clustering_final import FINAL
from clustering_final_analysis import NAMES
from quote_representations import sha256_file
from quote_similarity import ROOT


STORY = FINAL/"Storytelling"
SOURCE = FINAL/"Selection"/"StoryData"
CHAPTERS = ("Dataset","Preprocessing","Representation","QuoteClustering",
            "DirectAuthorClustering","ThematicAuthorClustering","Comparison")
CORE = {1,2,5,10,11,12,13,14,16,20,23,24,26,27,28}
INK = "#263748"
COLORS = ("#0072B2","#009E73","#D55E00","#6B4C9A","#B57F00","#465B70","#B04A85","#56B4E9")
REP = dict(zip(NAMES,COLORS))
CLUSTERS = (*COLORS,*plt.get_cmap("tab20b").colors,*plt.get_cmap("tab20c").colors)
PICKS = [29,14,6,24,13]
DIRS = {"A":"QuoteLevel","B":"DirectAuthor","C":"ThematicAuthor"}

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"text.color":INK,"axes.labelcolor":INK,"axes.titlecolor":INK,
                     "svg.fonttype":"none"})


def saved(name):
    return pd.read_csv(SOURCE/f"{name}.csv")


def analysis(code,name):
    return pd.read_csv(FINAL/"Interpretation"/DIRS[code]/"Tables"/f"{name}.csv")


def contrast(name):
    return pd.read_csv(FINAL/"Interpretation"/"Comparison"/"Tables"/f"{name}.csv")


def canvas(ncols=1,nrows=1,width=8.5,height=5):
    fig,axes=plt.subplots(nrows,ncols,figsize=(width,height),layout="constrained",squeeze=False)
    for ax in axes.flat:
        ax.set_axisbelow(True)
    return fig,axes


def slug(title):
    ascii_title = normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", ascii_title.casefold()).strip("_")


def percent(ax, axis="y"):
    getattr(ax,f"{axis}axis").set_major_formatter(PercentFormatter(1))


def bars(ax,data,label,value,color=COLORS[0],top=8,xlabel=None):
    rows=data.nlargest(top,value).sort_values(value)
    ax.barh(rows[label],rows[value],color=color)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(axis="x",alpha=.16)


def color(group):
    return CLUSTERS[int(group)%len(CLUSTERS)]


def heat(ax,data,fig,label,vmin=None,vmax=None,cmap="viridis",show_x=True):
    im=ax.imshow(data,aspect="auto",cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_yticks(range(len(data.index)),data.index,fontsize=8)
    if show_x:
        ax.set_xticks(range(len(data.columns)),data.columns,rotation=47,ha="right",fontsize=8)
    else:
        ax.set_xticks([])
    fig.colorbar(im,ax=ax,label=label,shrink=.78)
    return im


class Publication:
    def __init__(self):
        self.items=[]
        self.selection=pd.read_csv(FINAL/"Selection"/"final_selection.csv").set_index("approach")

    def emit(self,fig,number,chapter,title,question,caption,finding,sources,approach="",relative=None):
        fig.suptitle(title,fontsize=14,fontweight="semibold")
        engine=fig.get_layout_engine()
        if engine is not None:
            engine.set(rect=(.012,.025,.975,.95))
        is_core=isinstance(number,int) and number in CORE
        collection = ("Research figures" if isinstance(number,int) else
                      "Cluster cards" if relative and "/ClusterCards/" in relative else "Appendix figures")
        identifier=f"{CHAPTERS[chapter-1].casefold()}_{slug(title)}"
        filename=relative or f"Storytelling/{CHAPTERS[chapter-1]}/{slug(title)}.png"
        target=FINAL/filename
        target.parent.mkdir(parents=True,exist_ok=True)
        for extension in (".png",".svg"):
            fig.savefig(target.with_suffix(extension),dpi=180,facecolor="white")
        plt.close(fig)
        roots = [SOURCE, FINAL/"Selection", FINAL/"Interpretation"/"Comparison"/"Tables"]
        roots.extend(FINAL/"Interpretation"/DIRS[key]/"Tables" for key in reversed(approach))
        provenance = []
        for item in map(str.strip,sources.split(";")):
            if item.startswith("../") and (FINAL/item).is_file():
                provenance.append(item)
                continue
            matches = [root/item for root in roots if (root/item).is_file()]
            if not matches:
                raise ValueError(f"Unknown figure source {item!r} for {title}.")
            provenance.append(matches[0].relative_to(FINAL).as_posix())
        self.items.append(dict(figure_id=identifier,chapter=chapter,path=filename,
                               vector_path=target.with_suffix(".svg").relative_to(FINAL).as_posix(),title=title,
                               research_question=question,caption=caption,main_finding=finding,source_artifacts="; ".join(provenance),
                               source_experiment_id=" | ".join(self.selection.loc[key,"experiment_id"] for key in approach),
                               collection=collection,designation="Core analysis" if is_core else "Appendix"))

    def catalog(self):
        data=pd.DataFrame(self.items)
        table(STORY/"figure_catalog.csv",data)
        lines=["# Final figure catalog",""]
        for item in self.items:
            path="../"+item["path"]
            lines.extend([f"## {item['title']}","",
                          f"{item['caption']} {item['main_finding']}","",""
                          f"[PNG]({path}) · [SVG](../{item['vector_path']}) · {item['designation']}",""])
        (STORY/"figure_catalog.md").write_text("\n".join(lines),encoding="utf-8")
        chapter_notes=[
            ("Who and what do the quotes represent?","Use screened authors and distinct valid quotes.",
             "Representation is uneven, so the five-quote threshold is a practical population definition.",
             "The text must be normalized before it can be represented."),
            ("What changes when words are normalized?","Preserve negations and compare interpretable vocabulary choices.",
             "Stopword filtering reduces frequent function words and stemming reduces vocabulary.",
             "That vocabulary defines the sparse space used for comparisons."),
            ("How does representation affect similarity?","Compare lexical, latent and embedding spaces on common rows.",
             "Lexical zeros and Sentence-BERT thematic retrieval reflect different neighborhood geometry.",
             "Examine global partitions with both silhouette and coverage."),
            ("Do quote clusters have readable contents?","Use the full-coverage latent solution and inspect its strongest and weakest groups.",
             "Reading and love recur alongside dialogue and mixed vocabulary.",
             "Those same quotes can be pooled to represent authors."),
            ("Which sampled authors are close in embedding space?","Weight authors equally and preserve all 108 profiles.",
             "Three direct groups have modest separation and show bootstrap sensitivity.",
             "The distributions of quote groups give a second author view."),
            ("Which authors discuss similar mixtures of themes?","Use the 30 final quote clusters and Hellinger distances.",
             "Twelve groups cover all authors, with several sparse and weakly separated profiles.",
             "Compare the two views on identical author IDs."),
            ("Do the two author views agree and persist?","Compare exact assignments and the fixed-configuration robustness evidence.",
             "Named pairs show both shared and view-specific proximity, with substantial uncertainty.",
             "Treat the groups as exploratory evidence about the sampled corpus."),
        ]
        lines=["# English Quotes research narrative","",
               f"The core analysis contains {len(CORE)} figures. The complete catalog and cluster atlas support the appendix."]
        for i,(question,choice,finding,transition) in enumerate(chapter_notes,1):
            subset=data.loc[data.chapter.eq(i)&data.collection.eq("Research figures")]
            supporting=[f"[{r.title}](../{r.path})" for r in subset.itertuples() if r.designation=="Core analysis"]
            lines.extend(["",f"## {question}","",choice,"",finding,""," · ".join(supporting),"",transition])
        (FINAL/"Reports"/"storytelling.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def dataset(book):
    a=saved("author_counts")
    top=a.nlargest(10,"quote_count")
    fig,ax=canvas()
    bars(ax[0,0],top,"author","quote_count",top=10,xlabel="Valid screened quotations")
    book.emit(fig,1,1,"Most represented authors","How uneven is author support?",
              "Bars count distinct valid quotations for the ten most represented screened authors.",
              f"{top.iloc[0].author} has the largest sample, with {top.iloc[0].quote_count} quotes.","author_counts.csv")
    coverage=saved("author_thresholds")
    fig,ax=canvas()
    a=ax[0,0]
    a.bar(coverage.threshold.astype(str),coverage.eligible_authors,color=[COLORS[0],COLORS[1],COLORS[0],COLORS[0]])
    a.bar_label(a.containers[0])
    a.set(xlabel="Minimum valid quotes per screened author",ylabel="Eligible authors",ylim=(0,120))
    book.emit(fig,2,1,"How many authors have enough quotations?","Which author population is practical?",
              "Each bar counts authors meeting the minimum support on the same screened inventory.",
              "The selected five-quotation threshold includes 108 authors. Thresholds ten and twenty retain 54 and 22.","author_thresholds.csv")
    lengths=saved("lengths").word_tokens
    fig,ax=canvas()
    a=ax[0,0]
    cutoff=int(np.ceil(lengths.quantile(.99)))
    a.hist(lengths,bins=np.linspace(0,cutoff,26),color=COLORS[0])
    for q,style in ((.1,":"),(.5,"-"),(.9,":")):
        a.axvline(lengths.quantile(q),c=COLORS[2],ls=style)
    a.set(xlabel="Word tokens per quotation",ylabel="Quotation count")
    book.emit(fig,3,1,"Quotation lengths","How long are the texts?",
              f"The histogram displays lengths through the 99th percentile. Vertical lines mark the 10th, 50th and 90th percentiles.",
              f"The median length is {lengths.median():.0f} words, and the 10th to 90th percentile interval is {lengths.quantile(.1):.0f} to {lengths.quantile(.9):.0f}.","lengths.csv")
    tags=saved("tag_counts")
    fig,ax=canvas()
    bars(ax[0,0],tags,"tag","quotes",top=10,xlabel="Quotes carrying the tag")
    book.emit(fig,4,1,"Most frequent screened tags","Which labels are common?",
              "Each bar counts quotations carrying a tag. A quotation can contribute to multiple bars.",
              f"The most frequent normalized tag is {tags.iloc[0].tag}, with {tags.iloc[0].quotes} quotes.","tag_counts.csv")


def preprocessing(book):
    prep=saved("preprocessing").set_index("variant_id")
    short=["Minimal input","Contraction normalization","Stopword filtering","Dialogue-word trial"]
    part=prep.loc[["p0","p4","p5","p7"]]
    fig,ax=canvas(2,width=11)
    for pane,field,label in zip(ax.flat,("total_tokens","vocabulary_size"),("Token count","Vocabulary size")):
        pane.barh(short[::-1],part[field].to_numpy()[::-1],color=COLORS[0])
        pane.set_xlabel(label)
    book.emit(fig,5,2,"How preprocessing changes the text corpus","What changes before vectorization?",
              "The panels compare token counts and distinct normalized words in the previously prepared 2,481-quote corpus.",
              f"Stopword filtering retains {part.iloc[2].total_tokens:,} of {part.iloc[1].total_tokens:,} tokens after contraction normalization.","preprocessing.csv")
    part=prep.loc[["p5","p8","p9","p10"]]
    fig,ax=canvas()
    ax[0,0].bar(["No morphology","Porter stemming","Snowball stemming","WordNet lemmatization"],part.vocabulary_size,
                color=[COLORS[0],COLORS[1],COLORS[3],COLORS[4]])
    ax[0,0].set_ylabel("Vocabulary size")
    book.emit(fig,6,2,"Stemming and lemmatization","How much does morphology compress the vocabulary?",
              "The starting token set is the same stopword-filtered representation.",
              f"Snowball gives the smallest vocabulary here, with {part.loc['p9','vocabulary_size']:,} distinct forms.","preprocessing.csv")
    stop=saved("stopwords")
    fig,ax=canvas(2,width=11)
    for pane,(stage,data) in zip(ax.flat,stop.groupby("stage",sort=False)):
        bars(pane,data,"term","count",top=10,xlabel="Occurrences")
        pane.set_title(stage)
    book.emit(fig,7,2,"Removing stopwords changes frequent terms","Which vocabulary is emphasized?",
              "Bars are the ten most frequent normalized words before and after the saved stopword filter.",
              "Frequent function words give way to content and negation terms. Not remains present.","stopwords.csv")
    author=saved("author_counts").nlargest(1,"quote_count").iloc[0]
    ids={int(i) for i in str(author.canonical_quote_ids).split()}
    tokens={"p4":Counter(),"p5":Counter()}
    import json
    with (ROOT/"Preprocessing"/"preprocessing_variants.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            data=json.loads(line)
            if data["canonical_quote_id"] in ids:
                for variant in tokens:
                    tokens[variant].update(data["tokens"][variant])
    fig,ax=canvas(2,width=11)
    for pane,variant,step in zip(ax.flat,tokens,("Before stopword filtering","After stopword filtering")):
        cloud(pane,tokens[variant],step)
    book.emit(fig,"P1",2,f"Optional word cloud comparison for {author.author}",
              "How does stopword filtering change one author's sampled vocabulary?",
              f"Word sizes represent token frequency for the same {len(ids)} valid screened quotations.",
              "Filtering changes which words are most visible. The example uses the stored author cohort and token variants.",
              "author_counts.csv; ../Preprocessing/preprocessing_variants.jsonl")


def representation(book):
    h=saved("histograms")
    fig,ax=canvas()
    a=ax[0,0]
    for rid in ("R04","R11","R17","R21"):
        group=h.loc[h.representation_id.eq(rid)].sort_values("bin_left")
        a.plot(group.bin_left,group.pairs/group.pairs.sum(),c=REP[rid],label=NAMES[rid])
    a.set_yscale("symlog",linthresh=.002)
    a.set(xlabel="Pairwise cosine similarity",ylabel="Fraction of pairs",xlim=(-1,1),ylim=(0,.82),
          yticks=[0,.001,.01,.1,.75])
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    a.legend(frameon=False,loc="upper left")
    book.emit(fig,8,3,"Similarity distributions differ by representation","What similarities does each vector space emphasize?",
              "Each curve is the fraction of all common-corpus pairs in each cosine bin. The vertical scale expands small fractions.",
              "Filtered TF-IDF has a concentrated zero bin and mean GloVe embeddings concentrate at high cosine values.","histograms.csv")
    zero=saved("similarity").query("corpus_scope=='Main common corpus'").copy()
    zero["display"]=zero.representation_id.map(NAMES)
    fig,ax=canvas()
    vals=zero.sort_values("zero_similarity_fraction")
    a=ax[0,0]
    a.barh(vals.display,vals.zero_similarity_fraction,color=vals.representation_id.map(REP))
    a.bar_label(a.containers[0],labels=[f"{v:.1%}" for v in vals.zero_similarity_fraction],padding=4)
    percent(a,"x")
    a.set(xlabel="Pairs with zero cosine similarity",xlim=(0,max(.82,vals.zero_similarity_fraction.max()+.1)))
    book.emit(fig,9,3,"Zero similarity is common in lexical representations","How often do two quotes have no shared vector signal?",
              "The bars count exact zero-cosine pairs among common valid quotes.",
              "Filtered lexical representations contribute the largest fraction of zero similarities.","similarity.csv")
    ret=saved("retrieval").query("mode=='Cross-author' and k==10 and metric=='shared_tag_precision'").copy()
    ret=ret.sort_values("observed")
    fig,ax=canvas()
    a=ax[0,0]
    a.barh(ret.representation_id.map(NAMES),ret.observed,color=ret.representation_id.map(REP))
    a.scatter(ret.random_mean,np.arange(len(ret)),c="black",s=26,marker="|",label="Matched random baseline")
    a.legend(frameon=False)
    percent(a,"x")
    a.set_xlabel("Shared-tag precision among ten cross-author neighbors")
    high=ret.iloc[-1]
    book.emit(fig,10,3,"Which representations retrieve related quotations?","Can nearby quotes share thematic tags across authors?",
              "Bars show the observed precision among screened, different-author neighbors. Marks show the matched random baseline.",
              f"{NAMES[high.representation_id]} leads at {high.observed:.1%}, compared with {high.random_mean:.1%} under the matched baseline.","retrieval.csv")
    coords=saved("quote_coordinates")
    fig,axes=canvas(3,2,width=13,height=7)
    for col,rid in enumerate(("R04","R11","R21")):
        data=coords.loc[coords.representation_id.eq(rid)]
        for row,ax in enumerate(axes[:,col]):
            scatter_background(ax,data)
            if row==0:
                for tag,shade in zip(("love","books","death"),COLORS[:3]):
                    t=data.loc[data[tag]]
                    ax.scatter(t.x,t.y,color=shade,s=9,alpha=.72,label=tag)
            else:
                author=analysis("A","screened_author_overlay").set_index("canonical_quote_id").screened_author
                attr=data.canonical_quote_id.map(author)
                for name,shade in zip(("Cassandra Clare","J.K. Rowling","Oscar Wilde"),COLORS[:3]):
                    t=data.loc[attr.eq(name)]
                    ax.scatter(t.x,t.y,color=shade,s=9,alpha=.72,label=name)
            ax.set_title(NAMES[rid] if row==0 else "Selected screened authors",fontsize=10)
        axes[0,col].legend(loc="best",fontsize=8,frameon=False)
        axes[1,col].legend(loc="best",fontsize=7,frameon=False)
    book.emit(fig,11,3,"Theme and author overlays in quotation space","Do themes and authors occupy similar regions?",
              "The top row highlights three overlapping tags. The bottom row highlights selected screened authors in the same fitted UMAP coordinates.",
              "Local regions can reflect themes, author identity or narrative vocabulary. The maps are visual summaries; clustering used the original feature spaces.","quote_coordinates.csv")
    fig,ax=canvas(3,width=12)
    for pane,rid in zip(ax.flat,("R04","R11","R21")):
        data=coords.loc[coords.representation_id.eq(rid)]
        scatter_background(pane,data)
        x=data.loc[data.character]
        pane.scatter(x.x,x.y,c=COLORS[2],s=13,alpha=.8)
        pane.set_title(NAMES[rid])
    book.emit(fig,"R1",3,"Optional character-name overlay","Where are name-bearing quotations located?",
              "Highlighted quotes contain one or more of the inspected character-name tokens.",
              "Name effects can create localized areas, especially in the latent and dense maps.","quote_coordinates.csv")


def scatter_background(ax,data):
    ax.scatter(data.x,data.y,color="#BFCCD2",s=6,alpha=.45,linewidths=0,rasterized=True)
    ax.set(xticks=[],yticks=[],xlabel="Projection coordinate 1",ylabel="Projection coordinate 2")


def silhouettes(ax, membership, names=None):
    start=0
    ticks,labels=[],[]
    for label,group in membership.groupby("cluster"):
        values=np.sort(group.silhouette)
        y=np.arange(start,start+len(values))
        ax.fill_betweenx(y,0,values,color=color(label),alpha=.86)
        ticks.append(y.mean()); labels.append(names[label] if names and len(names)<20 else "")
        start+=len(values)+2
    ax.axvline(membership.silhouette.mean(),color=INK,ls="--",lw=1.1,label="Mean")
    ax.axvline(0,color="#8493A2",lw=.8)
    ax.set(xlabel="Individual silhouette",ylabel="Observations sorted by cluster",yticks=ticks if any(labels) else [],
           yticklabels=labels if any(labels) else [])
    ax.legend(frameon=False,loc="lower right",fontsize=8)


def cloud(ax, frequencies, title):
    values={str(key):float(value) for key,value in frequencies.items() if value>0}
    if values:
        image=WordCloud(width=560,height=220,max_words=40,background_color="white",random_state=42,
                        colormap="viridis",prefer_horizontal=.9).generate_from_frequencies(values)
        ax.imshow(image,interpolation="bilinear")
    ax.set_title(title,fontsize=11)
    ax.set_axis_off()


def quotation(book):
    rs=saved("A_results")
    profiles=analysis("A","cluster_statistics").set_index("cluster")
    names=profiles.label.to_dict()
    coordinates=saved("quote_coordinates").query("representation_id=='R11'")
    membership=analysis("A","assignments")
    coordinates=coordinates.merge(membership,on="canonical_quote_id",validate="one_to_one")
    a_selection=book.selection.loc["A"]
    fig,ax=canvas()
    a=ax[0,0]
    curves=rs.query("algorithm=='Spherical K-Means' and sweep_pass=='screen'")
    for rid,group in curves.groupby("representation"):
        group=group.sort_values("requested_k")
        a.plot(group.requested_k,group.primary_silhouette,marker=".",c=REP[rid],label=NAMES[rid])
    a.scatter([30],[a_selection.primary_silhouette],marker="*",s=170,c=COLORS[2],zorder=8,label="Selected final fit")
    a.set(xlabel="Quotation clusters",ylabel="Cosine silhouette")
    a.legend(frameon=False,fontsize=8,ncol=2)
    book.emit(fig,12,4,"Selecting the number of quotation clusters","Which full-coverage centroid solution is useful?",
              "Lines show the common five-restart search. The star shows the retained LSA fit after twenty starts.",
              f"The retained solution uses 30 clusters and cosine silhouette {a_selection.primary_silhouette:.3f}.","A_results.csv; final_selection.csv","A")
    fig,ax=canvas(2,width=12)
    a,b=ax.flat
    den=rs.loc[rs.algorithm.isin(["DBSCAN","HDBSCAN"])&rs.status.eq("valid")]
    for model,group in den.groupby("algorithm"):
        a.scatter(group.coverage,group.primary_silhouette,s=12,alpha=.42,label=model)
    raw=den.nlargest(1,"primary_silhouette").iloc[0]
    a.scatter([1,raw.coverage],[a_selection.primary_silhouette,raw.primary_silhouette],marker="*",c=COLORS[2],s=130)
    a.annotate(f"Highest silhouette\n{int(raw.assigned)} assigned",(raw.coverage,raw.primary_silhouette),(.18,.84),
               arrowprops={"arrowstyle":"-","color":INK},fontsize=9)
    a.set(xlabel="Assigned coverage",ylabel="Cosine silhouette",title="Density fits and selected centroid model")
    percent(a,"x")
    a.legend(frameon=False,fontsize=8)
    hier=rs.query("representation=='R17' and algorithm=='HAC' and status=='valid'").nlargest(1,"primary_silhouette").iloc[0]
    b.barh(["Selected LSA fit","Highest mean-GloVe hierarchical fit"],[profiles.quote_share.max(),hier.largest_share],color=[REP["R11"],REP["R17"]])
    b.set(xlabel="Share in the largest cluster",xlim=(0,1.02),title="Cluster dominance")
    percent(b,"x")
    book.emit(fig,13,4,"High silhouette can hide low coverage","Which numerical maxima are misleading?",
              "The left panel plots density coverage alongside silhouette. The right panel contrasts the largest-cluster share of two full-coverage fits.",
              "The raw density maximum covers 62 quotes. The highest mean-GloVe hierarchical score accompanies a nearly corpus-wide cluster.","A_results.csv; final_selection.csv","A")
    fig,axes=canvas(2,width=12,height=6)
    a,b=axes.flat
    a.bar(profiles.index+1,profiles.quotes,color=[color(j) for j in profiles.index])
    a.set(xlabel="Quotation groups in saved order",ylabel="Quotes",title="Cluster sizes")
    silhouettes(b,membership)
    b.set_title("Silhouette distribution")
    book.emit(fig,14,4,"The selected quotation partition","How balanced and coherent are the selected groups?",
              "The bars count quotes per cluster. Each colored band shows individual silhouettes for one cluster.",
              f"Group sizes range from {profiles.quotes.min()} to {profiles.quotes.max()}. Negative scores show overlap at individual quote level.","cluster_statistics.csv; assignments.csv","A")
    fig,axes=canvas(2,width=13,height=6)
    a,b=axes.flat
    for label,group in coordinates.groupby("cluster"):
        a.scatter(group.x,group.y,s=7,alpha=.66,color=color(label),rasterized=True)
    a.set(title="All quotation groups",xticks=[],yticks=[],xlabel="UMAP coordinate 1",ylabel="UMAP coordinate 2")
    scatter_background(b,coordinates)
    for label in PICKS:
        group=coordinates.loc[coordinates.cluster.eq(label)]
        b.scatter(group.x,group.y,s=10,alpha=.72,color=color(label),label=names[label])
    b.set_title("Selected examples")
    b.legend(fontsize=8,frameon=False,loc="best")
    book.emit(fig,15,4,"A map of the selected quotation groups","Where do the selected groups appear on the existing map?",
              "The panels use the same LSA UMAP coordinates. The right panel highlights five examples.",
              "Some groups overlap in the map, consistent with modest separation in the original LSA space.","quote_coordinates.csv; assignments.csv","A")
    fig,axes=canvas(width=8.5,height=4.5)
    ax=axes[0,0]
    tick=np.arange(len(PICKS))
    examples=profiles.loc[PICKS]
    for offset,metric,label,shade in ((-.23,"top_tag_share","Most frequent tag",COLORS[0]),
                                      (0,"character_share","Inspected character names",COLORS[2]),
                                      (.23,"negative_share","Negative silhouette",COLORS[3])):
        ax.barh(tick+offset,examples[metric],height=.21,label=label,color=shade)
    ax.set(yticks=tick,yticklabels=examples.label,xlabel="Share of quotations within cluster",xlim=(0,1))
    ax.invert_yaxis()
    percent(ax,"x")
    ax.legend(loc="lower right",frameon=False,fontsize=8)
    ax.grid(axis="x",alpha=.2)
    book.emit(fig,16,4,"Different kinds of quotation clusters","Which different kinds of structure emerged?",
              "The plot compares tag concentration, inspected character names, and negative silhouette across five groups. The atlas contains representative quotes and terms.",
              "The leading tag is frequent in the reading and love groups. Fictional dialogue has a stronger character-name signal than the other examples.","cluster_statistics.csv","A")
    annot=analysis("A","metadata_enrichment")
    fig,axes=canvas(2,width=14,height=6.4)
    for ax,kind,value in zip(axes.flat,("Tag","Screened author"),("enrichment","share")):
        selected=annot.loc[annot.cluster.isin(PICKS)&annot.kind.eq(kind)]
        if kind=="Tag":
            selected=selected.loc[selected["count"].ge(5)]
        keep=selected.groupby("annotation")["count"].sum().nlargest(7).index
        grid=selected.loc[selected.annotation.isin(keep)].pivot(index="cluster",columns="annotation",values=value).reindex(PICKS).fillna(0)
        if kind=="Tag":
            grid=grid.clip(upper=8)
        grid.index=grid.index.map(names)
        heat(ax,grid,fig,"Enrichment (capped at 8)" if kind=="Tag" else "Share of all quotes")
        ax.set_title("Tag enrichment" if kind=="Tag" else "Screened author composition")
    book.emit(fig,17,4,"Themes and authors across quotation clusters","Which annotations are overrepresented?",
              "Tag enrichment compares each cluster with the full quote corpus and displays only cells with at least five occurrences. Author shares use all quotes in each cluster.",
              "Books and love distinguish thematic examples, and named-author concentration helps explain fictional dialogue.","metadata_enrichment.csv; cluster_labels.csv","A")


def author_map(ax,coords,membership,clusters,title,labels=None):
    values=coords.merge(membership[["author_id","cluster"]],on="author_id",validate="one_to_one")
    for group,block in values.groupby("cluster"):
        ax.scatter(block.x,block.y,color=color(group),s=22,alpha=.85,label=f"Group of {clusters.loc[group,'medoid']}")
    for group,row in clusters.iterrows():
        if labels is not None and group not in labels:
            continue
        item=values.loc[values.author_id.eq(row.medoid_author_id)].iloc[0]
        ax.annotate(row.medoid,(item.x,item.y),xytext=(4,4+7*(group%2)),textcoords="offset points",fontsize=7)
    ax.set(title=title,xlabel="PCA coordinate 1",ylabel="PCA coordinate 2",xticks=[],yticks=[])


def theme_display(theme,limit=6):
    leading=theme.groupby("theme").lift.apply(lambda values: values.abs().max()).nlargest(limit).index
    grid=theme.pivot(index="cluster",columns="theme",values="share")
    selected=grid.loc[:,leading].copy()
    selected["Other themes"]=(1-selected.sum(axis=1)).clip(0,1)
    return selected


def authors_figures(book):
    b=book.selection.loc["B"]; c=book.selection.loc["C"]
    r=saved("B_results").query("algorithm=='Spherical K-Means' and threshold==5 and requested_k.notna()")
    fig,ax=canvas()
    a=ax[0,0]
    for rid,group in r.groupby("representation"):
        key="R"+rid[1:]
        width=2.4 if rid=="A21" else 1.15
        group=group.sort_values("requested_k")
        a.plot(group.requested_k,group.primary_silhouette,marker=".",color=REP[key],lw=width,label=NAMES[key])
    a.scatter([3],[b.primary_silhouette],s=155,marker="*",c=COLORS[2],zorder=8,label="Selected author model")
    a.set(xlabel="Author clusters",ylabel="Cosine silhouette")
    a.legend(ncol=2,frameon=False,fontsize=8)
    book.emit(fig,19,5,"Selecting direct author clusters","How does separation change with group count?",
              "Curves compare spherical K-Means on the six direct profiles for the same 108 authors.",
              f"The selected Sentence-BERT solution contains three groups and has silhouette {b.primary_silhouette:.3f}.","B_results.csv; final_selection.csv","B")
    stats=analysis("B","cluster_statistics").set_index("cluster")
    members=analysis("B","membership")
    coords=saved("B_coordinates")
    fig,ax=canvas(2,width=12,height=5.8)
    a,k=ax.flat
    author_map(a,coords,members,stats,"Direct author embedding projection")
    a.legend(fontsize=8,frameon=False)
    k.bar(range(len(stats)),stats.authors,color=[color(i) for i in stats.index])
    k.bar_label(k.containers[0])
    k.set(xticks=range(len(stats)),xticklabels=stats.medoid,ylabel="Authors",xlabel="Representative author")
    k.tick_params(axis="x",rotation=22)
    book.emit(fig,20,5,"Semantic groups of authors","How are the 108 authors distributed?",
              "The PCA map labels group medoids and the companion chart shows membership counts.",
              "The groups contain 24, 58 and 26 authors. Their low silhouette indicates overlap in the original space.","B_coordinates.csv; membership.csv; cluster_statistics.csv","B")
    words=analysis("B","terms")
    tags=analysis("B","tag_enrichment")
    word_grid=words.pivot(index="cluster",columns="term",values="class_tfidf").fillna(0)
    word_grid=word_grid.loc[:,word_grid.max(axis=0).nlargest(10).index].set_axis(stats.medoid)
    tag_grid=tags.pivot(index="cluster",columns="tag",values="author_balanced_share").fillna(0)
    tag_grid=tag_grid.loc[:,tag_grid.max(axis=0).nlargest(10).index].set_axis(stats.medoid)
    fig,axes=canvas(2,width=11,height=3.9)
    heat(axes[0,0],word_grid,fig,"Class-based TF-IDF")
    heat(axes[0,1],tag_grid,fig,"Author-balanced tag fraction")
    axes[0,0].set_title("Distinctive vocabulary")
    axes[0,1].set_title("Screened tags")
    book.emit(fig,21,5,"What characterizes the direct author groups?","Which language and tags describe the sampled quotes?",
              "Each row summarizes one group after giving every author equal weight. The appendix cards contain the associated word clouds.",
              "The groups show different lexical emphases, with broad tags recurring across them.","terms.csv; tag_enrichment.csv","B")
    results=saved("C_results").query("threshold==5 and algorithm=='K-Means'").sort_values("requested_k")
    fig,ax=canvas()
    a=ax[0,0]
    a.plot(results.requested_k,results.primary_silhouette,color=COLORS[0],marker="o")
    a.scatter([12],[c.primary_silhouette],s=145,marker="*",c=COLORS[2],zorder=9)
    a.set(xlabel="Author clusters",ylabel="Hellinger silhouette",xticks=range(2,16))
    book.emit(fig,23,6,"Selecting thematic author clusters","Which K-Means cut is strongest for the fixed source?",
              "All points use the same profiles from the 30 selected quotation groups and the same 108 authors.",
              f"The saved 12-group fit has the highest K-Means silhouette for this source ({c.primary_silhouette:.3f}) and zero singleton groups.","C_results.csv; final_selection.csv","C")
    theme=analysis("C","cluster_theme_matrix")
    grid=theme_display(theme)
    stat=analysis("C","cluster_statistics").set_index("cluster")
    grid.index=stat.loc[grid.index,"medoid"]
    fig,axes=canvas(2,width=13,height=6.8)
    a,k=axes.flat
    a.barh(grid.index,stat.authors,color=[color(i) for i in stat.index]); a.invert_yaxis()
    a.set(xlabel="Authors",title="Cluster sizes")
    grid.plot.barh(stacked=True,ax=k,color=[*COLORS[:len(grid.columns)-1],"#C6CED7"],width=.8)
    k.invert_yaxis()
    k.set(xlabel="Equal-author mean profile share",ylabel="",title="Average thematic profiles")
    percent(k,"x")
    k.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,fontsize=7,frameon=False)
    book.emit(fig,24,6,"Authors grouped by thematic interests","Which mixtures describe groups of authors?",
              "The bars on the left show members. The right summarizes six distinctive themes plus Other themes, with equal author weights.",
              "Groups differ in topic mixture and several still share broad, mixed quotation groups.","cluster_statistics.csv; cluster_theme_matrix.csv","C")
    grid=theme.pivot(index="cluster",columns="theme",values="lift")
    chosen=grid.abs().max().nlargest(9).index
    grid=grid.loc[:,chosen].set_axis(stat.medoid)
    fig,ax=canvas(width=12,height=7)
    span=max(.03,float(np.abs(grid.to_numpy()).max()))
    heat(ax[0,0],grid,fig,"Share difference from the author population",cmap="RdBu_r",vmin=-span,vmax=span)
    book.emit(fig,25,6,"Which themes distinguish author groups?","Which themes are enriched relative to all authors?",
              "Cells show the group average share minus the all-author average share. Nine themes display the largest absolute differences.",
              "Both thematic and mixed-source components distinguish groups in this exploratory partition.","cluster_theme_matrix.csv","C")


def comparison(book):
    stats=contrast("agreement").iloc[0]
    matrix=contrast("contingency").set_index("direct_cluster")
    b=analysis("B","cluster_statistics").set_index("cluster")
    c=analysis("C","cluster_statistics").set_index("cluster")
    matrix.index=b.loc[matrix.index,"medoid"]
    matrix.columns=c.loc[matrix.columns.astype(int),"medoid"]
    fig,axes=canvas(width=13,height=5.7)
    ax=axes[0,0]
    heat(ax,matrix,fig,"Authors in both groups")
    ax.set(xlabel="Thematic groups by medoid",ylabel="Direct groups by medoid")
    for (i,j),value in np.ndenumerate(matrix.to_numpy()):
        ax.text(j,i,str(value),ha="center",va="center",fontsize=8,color="white" if value<matrix.values.max()*.65 else INK)
    book.emit(fig,26,7,"Do the final author partitions agree?","How often do the two views group the same authors?",
              "The contingency matrix counts common authors in each combination of direct and thematic clusters.",
              f"For all 108 authors, ARI is {stats.ari:.3f} and AMI is {stats.ami:.3f}. Top-five neighbor overlap is {stats.overlap_at_5:.1%}.","contingency.csv; agreement.csv","BC")
    fits=contrast("thematic_bootstrap_refits")
    summary=pd.read_csv(FINAL/"Selection"/"stability.csv")
    direct=summary.query("approach=='B' and perturbation=='Author bootstrap'").iloc[0]
    thresholds=contrast("fixed_thresholds")
    fig,axes=canvas(2,width=11)
    a,b=axes.flat
    a.bar(["Direct","Thematic"],[direct.mean_ari,fits.ari.mean()],color=COLORS[:2])
    a.set(title="Twenty quote-bootstrap refits",ylabel="Mean adjusted Rand index",ylim=(0,1))
    for j,(name,group) in enumerate(thresholds.groupby("approach")):
        b.plot(group.threshold,group.ari,marker="o",label=name,color=COLORS[j])
    b.set(title="Fixed configuration at higher thresholds",xlabel="Minimum quotes",ylabel="Adjusted Rand index",xticks=[10,20],ylim=(0,1))
    b.legend(frameon=False,fontsize=8)
    book.emit(fig,27,7,"How stable are the author similarities?","Do the author groups recur under changes to quote support?",
              "Bootstrap means compare each refit with its original partition. Threshold results compare matched authors at fixed model settings.",
              f"Mean bootstrap ARI is {direct.mean_ari:.3f} for the direct model and {fits.ari.mean():.3f} for the thematic model.","stability.csv; thematic_bootstrap_refits.csv; fixed_thresholds.csv","BC")
    cases=contrast("named_cases")
    fig,axes=canvas(2,width=10.5,height=4.9)
    category_colors=dict(zip(cases.case.unique(),COLORS))
    tick=np.arange(len(cases))
    for ax,metric,title in zip(axes.flat,("direct_cosine","thematic_hellinger"),
                               ("Direct cosine distance","Thematic Hellinger distance")):
        ax.scatter(cases[metric],tick,c=cases.case.map(category_colors),s=52,zorder=3)
        ax.set(xlabel=title,yticks=tick,yticklabels=[f"{a} and {b}" for a,b in zip(cases.author_a,cases.author_b)])
        ax.set_xlim(left=0)
        ax.invert_yaxis()
        ax.grid(axis="y",alpha=.2)
    axes[0,1].set_xlim(0,1)
    axes[0,1].set_yticklabels([])
    handles=[Line2D([],[],marker="o",color=shade,linestyle="",label=name) for name,shade in category_colors.items()]
    axes[0,1].legend(handles=handles,loc="best",fontsize=8,frameon=False)
    book.emit(fig,28,7,"Named author comparisons","Which author pairs agree or differ between approaches?",
              "The colored points show original-space distances for the same five pairs. Read each panel on its own distance scale.",
              "The reports describe each pair's clustering relationship, leading themes and representative quotations.","named_cases.csv; named_case_quotes.csv","BC")

def card_index(path,title,items,base=FINAL):
    prefix="../"*len(path.parent.relative_to(base).parts)
    html=["<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>",
          f"<title>{escape(title)}</title>",
          "<style>body{background:#f2f5f7;color:#233649;font:16px/1.5 system-ui;max-width:1220px;margin:2rem auto;padding:0 1rem}"
          "article{background:white;border:1px solid #d5dfe6;margin:1.3rem 0;padding:1rem}img{width:100%;height:auto}"
          "a{color:#1e587a}h1,h2{line-height:1.2}</style>",f"<h1>{escape(title)}</h1>"]
    for entry in items:
        png=prefix+entry["path"]
        vector=prefix+entry["vector_path"]
        html.extend([f"<article><h2>{escape(entry['title'])}</h2>",
                     f"<p>{escape(entry['caption'])} {escape(entry['main_finding'])}</p>",
                     f"<a href='{escape(png)}'><img loading='lazy' src='{escape(png)}' alt='{escape(entry['title'])}'></a>",
                     f"<a href='{escape(vector)}'>Vector figure</a></article>"])
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("\n".join(html),encoding="utf-8")


def quote_cards(book):
    stats=analysis("A","cluster_statistics").set_index("cluster")
    annotations=analysis("A","metadata_enrichment")
    terms=analysis("A","discriminative_terms")
    ex=analysis("A","quotation_examples")
    for label,row in stats.iterrows():
        fig,axes=canvas(4,2,width=18,height=8.5)
        a,b,c,d,e,f,g,h=axes.flat
        sig=terms.loc[terms.cluster.eq(label)]
        cloud(a,sig.set_index("term")["count"],"Frequency word cloud")
        cloud(b,sig.set_index("term")["class_tfidf"],"Class-based TF-IDF word cloud")
        bars(c,sig,"term","class_tfidf",top=10,xlabel="Class-based TF-IDF")
        c.set_title("Distinctive terms",fontsize=11)
        data=annotations.loc[annotations.cluster.eq(label)]
        tag=data.loc[data.kind.eq("Tag")]
        author=data.loc[data.kind.eq("Screened author")]
        for pane,part,column,name,xaxis in (
            (d,tag,"count","Top screened tags","Quotes"),
            (e,tag.loc[tag["count"].ge(5)],"enrichment","Enriched tags (support ≥ 5)","Cluster share / global share"),
            (f,author,"count","Most frequent authors","Screened quotes"),
            (g,author.loc[author["count"].ge(5)],"enrichment","Enriched authors (support ≥ 5)","Cluster share / global share"),
        ):
            pane.set_title(name,fontsize=11)
            if part.empty:
                pane.text(.5,.46,"No annotation at this support",ha="center",va="center",transform=pane.transAxes,fontsize=9)
                pane.axis("off")
            else:
                bars(pane,part,"annotation",column,top=10 if column=="count" and pane is d else 6,xlabel=xaxis)
                pane.tick_params(axis="y",labelsize=8)
        text=ex.loc[ex.cluster.eq(label)&ex.role.eq("Medoid")].iloc[0].text
        h.axis("off")
        h.text(0,.94,f"{row.quotes} quotes  |  silhouette {row.mean_silhouette:.3f}",fontweight="bold",transform=h.transAxes)
        h.text(0,.79,fill(shorten(" ".join(text.split()),225,placeholder="…"),34),fontsize=10,va="top",transform=h.transAxes)
        h.text(0,.24,fill(row.qualitative_evidence,35),fontsize=9,va="top",transform=h.transAxes)
        book.emit(fig,f"QC{label:02d}",4,row.label,"What evidence supports this cluster label?",
                  "The panels show term frequency, class-based TF-IDF, screened metadata and one actual medoid quote.",
                  f"{row.category}. {row.confidence} interpretation confidence. {row.negative_share:.1%} of quotes have negative silhouettes.",
                  "cluster_statistics.csv; discriminative_terms.csv; metadata_enrichment.csv; quotation_examples.csv","A",
                  relative=f"Interpretation/QuoteLevel/ClusterCards/{slug(row.label)}.png")
    card_index(FINAL/"Interpretation"/"QuoteLevel"/"ClusterCards"/"atlas.html",
               "English Quotes · quotation cluster atlas",
               [entry for entry in book.items if entry["path"].startswith("Interpretation/QuoteLevel/ClusterCards/")])


def appendices(book):
    for code in ("B","C"):
        data=analysis(code,"membership").sort_values(["cluster","centrality_rank"])
        stats=analysis(code,"cluster_statistics").set_index("cluster")
        labels={g:f"Group of {row.medoid}" for g,row in stats.iterrows()}
        matrix=analysis(code,"author_distances").set_index("author_id").loc[data.author_id,data.author_id]
        fig,axes=canvas(2,width=12.8,height=6.7)
        a,b=axes.flat
        im=a.imshow(matrix,aspect="equal",interpolation="nearest",cmap="viridis")
        for cutoff in np.cumsum(stats.authors)[:-1]-.5:
            a.axhline(cutoff,color="white",lw=.7); a.axvline(cutoff,color="white",lw=.7)
        metric="Cosine" if code=="B" else "Hellinger"
        a.set(title=f"{metric} distance by author cluster",xticks=[],yticks=[],xlabel="Authors in group order",ylabel="Authors in group order")
        fig.colorbar(im,ax=a,shrink=.73,label=f"{metric} distance")
        silhouettes(b,data,labels)
        b.set_title("Individual silhouette")
        label="Direct" if code=="B" else "Thematic"
        book.emit(fig,code+"D",5 if code=="B" else 6,f"{label} author distances and silhouettes",
                  "How close are authors within and between groups?",
                  "Rows and columns follow cluster membership. The companion panel shows silhouettes for the same authors.",
                  "The display uses original-space distances. Negative silhouettes indicate individual overlap.",
                  "author_distances.csv; membership.csv",code,relative=f"Interpretation/{DIRS[code]}/Figures/distances_and_silhouettes.png")
        if code=="B":
            tags=analysis(code,"tag_enrichment")
            rank=tags.groupby("tag").author_balanced_share.sum().nlargest(12).index
            grid=tags.loc[tags.tag.isin(rank)].pivot(index="cluster",columns="tag",values="enrichment").fillna(0)
            grid.index=stats.loc[grid.index,"medoid"]
            fig,ax=canvas(width=11,height=5.5)
            heat(ax[0,0],grid,fig,"Enrichment over equal-author population")
            book.emit(fig,"BE",5,"Tag enrichment in direct author groups","Which screened tags distinguish direct groups?",
                      "The matrix uses equal-author tag frequencies before comparison with the population.",
                      "Broad inspiration and love tags can recur even when their relative prevalence differs.","tag_enrichment.csv","B",
                      relative="Interpretation/DirectAuthor/Figures/tag_enrichment.png")
        else:
            coords=saved("C_coordinates")
            fig,ax=canvas(width=9,height=5.8)
            author_map(ax[0,0],coords,data,stats,"Thematic author profile PCA",set(stats.authors.nlargest(4).index))
            book.emit(fig,"CP",6,"Thematic author projection","Where do thematic groups lie in a two-dimensional view?",
                      "The PCA coordinates come from the same square-root author profiles. Colors correspond to the final author groups.",
                      "Only medoids of the four largest groups are named to keep the projection readable.","C_coordinates.csv; membership.csv","C",
                      relative="Interpretation/ThematicAuthor/Figures/author_projection.png")
            theme=analysis("C","cluster_theme_matrix")
            grid=theme.pivot(index="cluster",columns="theme",values="share")
            grid.index=stats.loc[grid.index,"medoid"]
            fig,ax=canvas(width=17,height=8.5)
            heat(ax[0,0],grid,fig,"Mean proportion")
            book.emit(fig,"CF",6,"All thematic author profile components","How are the complete thematic profiles distributed?",
                      "The appendix retains all 30 quote-cluster components for every author group.",
                      "Mixed and thematic source groups remain visible in the full matrix.","cluster_theme_matrix.csv","C",
                      relative="Interpretation/ThematicAuthor/Figures/full_theme_matrix.png")
        examples=analysis(code,"quotation_examples")
        terms=analysis(code,"terms")
        theme=analysis("C","cluster_theme_matrix") if code=="C" else None
        for group,row in stats.iterrows():
            fig,axes=canvas(3,width=13,height=4.8)
            a,b,c=axes.flat
            if theme is None:
                words=terms.loc[terms.cluster.eq(group)]
                cloud(a,words.nlargest(38,"author_balanced_frequency").set_index("term").author_balanced_frequency,"Author-balanced words")
                bars(b,words,"term","class_tfidf",top=6,xlabel="Class-based TF-IDF")
            else:
                profile=theme.loc[theme.cluster.eq(group)]
                bars(a,profile,"theme","share",top=5,xlabel="Mean thematic share")
                bars(b,profile,"theme","lift",top=5,xlabel="Difference from global share")
            c.axis("off")
            example=examples.loc[examples.cluster.eq(group)].iloc[0]
            text=shorten(" ".join(example.text.split()),165,placeholder="…")
            c.text(0,.92,f"{row.authors} authors · {row.associated_quotes if 'associated_quotes' in row else row.quotes} quotes",
                   transform=c.transAxes,fontsize=10,fontweight="bold")
            c.text(0,.70,fill(text,31),transform=c.transAxes,va="top",fontsize=10)
            book.emit(fig,f"{code}C{group:02d}",5 if code=="B" else 6,f"Author group represented by {row.medoid}",
                      "What evidence characterizes this author group?",
                      "The panels summarize equal-author frequencies and an actual quote by the medoid author.",
                      f"Average silhouette is {row.mean_silhouette:.3f}.",
                      "cluster_statistics.csv; quotation_examples.csv; terms.csv" if code=="B" else
                      "cluster_statistics.csv; quotation_examples.csv; cluster_theme_matrix.csv",code,
                      relative=f"Interpretation/{DIRS[code]}/ClusterCards/{slug(row.medoid)}.png")


def remove_superseded_figures(current):
    """Retire only older generated figures whose fingerprints still match the receipt."""
    manifest=FINAL/"final_manifest.json"
    if not manifest.is_file():
        return
    known=source_receipt(manifest)["figure_files"]
    allowed={"Storytelling","Figures","ClusterCards"}
    for name in sorted(set(known)-current):
        relative=Path(name)
        if relative.suffix not in (".png",".svg") or not allowed.intersection(relative.parts):
            continue
        path=(FINAL/relative).resolve()
        if not path.is_relative_to(FINAL.resolve()) or not path.is_file():
            continue
        if sha256_file(path)!=known[name]:
            raise ValueError(f"Superseded figure has local edits and was preserved: {relative}")
        path.unlink()
        parent=path.parent
        if parent!=FINAL.resolve() and not any(parent.iterdir()):
            parent.rmdir()


def render():
    book=Publication()
    dataset(book)
    preprocessing(book)
    representation(book)
    quotation(book)
    authors_figures(book)
    comparison(book)
    quote_cards(book)
    appendices(book)
    book.catalog()
    research=[entry for entry in book.items if entry["collection"]=="Research figures"]
    if len(research)!=26 or len({entry["figure_id"] for entry in book.items})!=len(book.items):
        raise ValueError("The final research figure inventory is inconsistent.")
    core=[entry for entry in research if entry["designation"]=="Core analysis"]
    if len(core)!=len(CORE):
        raise ValueError("The core analysis catalog is incomplete.")
    card_index(STORY/"Core"/"index.html","English Quotes · core analysis figures",core)
    remove_superseded_figures({entry[key] for entry in book.items for key in ("path","vector_path")})
    print(f"Rendered {len(research)} research figures and {sum('/ClusterCards/' in e['path'] for e in book.items)} cluster cards.",
          flush=True)
