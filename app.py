import streamlit as st
import pandas as pd
import plotly.express as px
import recommender_logic as rl

st.set_page_config(layout = "wide", page_title = "AI Recommender Lab Agent App")

if "history" not in st.session_state:
    st.session_state.history = []

if "metrics" not in st.session_state:
    st.session_state.metrics = {"clicks": 0, "impressions": 0}

st.title("AI Agent Dashboard: Personalized Feedback Recommender System")
st.caption("A dynamic visual presentation tracking you PEAS Framework configuration specs live on dataset matrices.")
st.markdown("_______")

st.sidebar.header("Data Setting Module")
data_path = "data/Viral_Social_Media_Trends.csv"
df = rl.load_data(data_path)

if df is None:
    st.sidebar.error(f"Inititalization Error: Could not find and validate {data_path}.")
    st.stop()
else:
    st.sidebar.success(f"Data Validation: Check {len(df)}")

st.sidebar.header("Reset Environment Memory")
if st.sidebar.button("Flush Persistent Sensor Logs"):
    st.session_state.history = []
    st.session_state.metrices = {"clicks": 0, "impressions": 0}
    st.rerun()

st.sidebar.header("Algorithm Actuators")
st.sidebar.write("Calibrate configuration parameters live to test long-term diversity optimization filters:")
diversity_weight = st.sidebar.slider("Diversity Index Weight (B Coefficient)", 0.0, 1.0, 0.35, step = 0.05)
engagement_weight = 1.0 - diversity_weight
st.sidebar.markdown(f"**Active Equation Weights:**\n$U = {engagement_weight:.2f} \\times \\text{{Engagement}} + {diversity_weight:.2f} \\times \\text{{Diversity}}$")

st.sidebar.header("System Evaluation Dashboard")
ctr = (st.session_state.metrics["clicks"] / st.session_state.metrics["impressions"] * 100) if st.session_state.metrics["impressions"] > 0 else 0.0

st.sidebar.metric(label="Click-Through Rate (CTR Metric)", value=f"{ctr:.2f}%")
st.sidebar.metric(label="Total Interaction Hits (Sensor Node Records)", value=len(st.session_state.history))

if st.session_state.history:
    st.sidebar.markdown("**Preference Profile Memory Matrix:**")
    st.sidebar.json(dict(pd.Series(st.session_state.history).value_counts()))

processed_feed = rl.run_model_or_algorithm(df, st.session_state.history, diversity_weight)
baseline_feed = rl.run_model_or_algorithm(df, st.session_state.history, diversity_weight=0.0)

top_recommendations = processed_feed.head(5)

col_feed, col_viz = st.columns([5,4])

with col_feed:
    st.markdown("Generate the Real Time Feed Ranking")
    st.caption("Interact with items via clicks to trigger the agent's sensors and watch the ranking update instantly.")

    for idx, row in top_recommendations.iterrows():
        st.session_state.metrics["impressions"] +=1

        with st.container(border=True):
            c1, c2 = st.columns([4, 1])

            with c1:
                st.markdown(f"### **Trend Topic Focus: `{row['Hashtag']}`**")
                st.markdown(f"**Format Types:** `{row['Content_Type']} | **Platform Source:** `{row['Platform']} | **Geographic Region:** `{row['Region']}")
                st.caption(f"Total Views: {row['Views']:,} | Likes: {row['Likes']:,} | Shares: {row['Shares']:,} | Comments: {row['Comments']:,}")

                with st.expander("View AI Mathematical Reasoning Analysis Steps"):
                    reasoning_log = rl.generate_explanation(row, st.session_state.history, diversity_weight)
                    st.write(reasoning_log)

            with c2:
                st.write("")
                st.write("")

                if st.button("Click", key = f"feed_node_{row['Post_ID']}_{idx}"):
                    st.session_state.history.append(row['Hashtag'])
                    st.session_state.metrics["clicks"] += 1
                    st.toast(f"Sensor logged interest vector matching: {row['Hashtag']}")
                    st.rerun()

with col_viz:
    st.markdown("Mathematicak Score Visualizations")
    fig = px.bar(
        top_recommendations,
        x = 'Post_ID',
        y = 'utility',
        color = 'utility',
        color_continuous_scale = "Viridis",
        title = 'Evaluated Optimization Utility Score Allocation per Post ID',
        labels = {'utility': 'Total Processed Utility (U)', 'Post_ID': 'Target Post Identifier'}
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("Internal Vector Value Distribution Grid")
    st.dataframe(
        top_recommendations[['Post_ID', 'Hashtag', 'engagement_score', 'diversity_score', 'utility']].rename(
            columns = {
                'engagement_score': "Engagement Metric Score",
                'diversity_score': "Diversity Index Score",
                'utility': "Calculated Output Utility"
            }
        ),
        hide_index=True
    )

    st.markdown("Live Multimodel Strategy Comparison Matrix")
    st.write("Comparing your Dynamic Configuration versus an Engagement-Maximizing Baseline Model:")

    comparison_df = pd.DataFrame({
        "Rank Position": range(1, 11),
        "Custom Feed (Active Model)": processed_feed.head(10)['Post_ID'].values,
        "Active Topic Tag": processed_feed.head(10)['Hashtag'].values,
        "Baseline Feed (Pure Engagement)": baseline_feed.head(10)['Post_ID'].values,
        "Baseline Topic Tag": baseline_feed.head(10)['Hashtag'].values
    })

    st.dataframe(comparison_df, hide_index=True)
    st.caption("Notice how adjusting the diversity slider instantly re-orders which posts bubble up, demonstrating the effect of balancing the trade-off.")



