import pandas as pd
import plotly.express as px

def scatter(frame, coords, groups, color_by="cluster"):
    plot = pd.DataFrame({"x":coords[:,0],"y":coords[:,1],"cluster":["Noise" if g == -1 else f"Cluster {g}" for g in groups],"document":frame.text.str.slice(0,180).to_numpy(), "id":range(len(frame))})
    if "label" in frame:
        plot["label"] = frame.label.to_numpy()
    opts = dict(data_frame=plot,x="x",y="y",color=color_by,hover_data=["id","document"],template="plotly_white",height=560)
    if coords.shape[1] == 3:
        plot["z"] = coords[:,2]
        fig = px.scatter_3d(z="z",**opts)
        fig.update_traces(marker=dict(size=3,opacity=.75))
    else:
        fig = px.scatter(**opts)
        fig.update_traces(marker=dict(size=7,opacity=.75))
    fig.update_layout(margin=dict(l=10,r=10,t=25,b=10),legend_title_text=color_by.title())
    return fig
