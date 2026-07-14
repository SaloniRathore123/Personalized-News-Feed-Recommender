===================================================================================================
1. Problem Statement & Objectives
===================================================================================================
Standard social media recommendation algorithms (such as those used by TikTok or X) face a critical engineering trade-off: Engagement vs. Content Diversity.
--> Problem: Optimizing exclusively for short-term user clicks creates a toxic "Filter Bubble" or radicalization loop, repeatedly serving identical, high-sensationalist content types. Conversely, introducing unrelated content arbitrarily degrades short-term engagement and drives down retention rates.
--> The Constraints: The agent operates under a Partially Observable, Stochastic, Multi-Agent, Sequential, and Dynamic environment. It must accurately predict user interest vectors using limited observation logs (clicks/likes) while dynamically balancing variety.
--> The Objective: Implement a functional, interactive AI Agent system that dynamically shifts recommendation rankings according to a user-calibrated Multi-Objective Utility Function, and explicitly exposes its mathematical reasoning to the end-user.
====================================================================================================
2. Methodology & Pipeline Architecture
====================================================================================================
The system utilizes a modular decoupled architecture dividing backend mathematical calculations from frontend state rendering:
a.	Problem Setup Module (Data Layer): The application ingests a data matrix consisting of 5,000 real-world content trends from Kaggle. Upon launch, it executes pipeline validation checks to ensure integrity across platform tags, categorical data, and engagement features.
b.	Interactive Sensor Layer: Active user clicks are routed into a state memory module (st.session_state.history). This mimics the Sensors layer by accumulating explicit interaction logs to construct the user's preference history vector.
c.	Core Algorithmic Actuator Engine: The processed feed gets updated dynamically via your exact assigned multi-objective optimization utility function:
U = (1.0 – β) x Engagement_Score  + β x Diversity_Index
d.	Explainability Framework: A dedicated mathematical disclosure card is computed alongside each post, showing the raw calculations for cosine similarity and diversity penalties.
e.	Evaluation Dashboard: The framework actively measures Click-Through Rate (CTR) and balances feed outputs alongside an engagement-maximizing baseline model (β = 0).

===================================================================================================
3. Artificial Intelligence Components Used
===================================================================================================
Feature Extraction & Vector Space Modeling: Natural Language Processing (NLP) is established using Scikit-Learn's TfidfVectorizer. The engine processes textual trend data and structural token patterns (token_pattern=r'(?u)\b\w+\b|#\w+') to map categorical hashtag strings into uniform spatial vector arrays.
Content Match Alignment (Engagement Score): The system handles real-time preference mapping by checking the distance between the composite User Profile Vector and the candidate database matrix using Cosine Similarity:
Similarity (A,B) = (A.B) / ||A||||B|| 
Mathematical Diversity Penalization Matrix: To calculate discovery value metrics, a sub-symbolic mathematical logic model maps current saturation levels using a inverse frequency decay rule:
Diversity_Index = 1 / (History Count+1)

====================================================================================================
4. Experimental Results & Discussion
====================================================================================================
--> Cold-Start Performance: When the profile interaction log remains empty (initial state), the system smoothly fails over to global platform trend baselines scaled directly by localized item interaction rates (Likes), maintaining a robust fallback presentation stream.
--> Effect of Calibrating the Parameter Trade-off (β):
    =>When configured under normal operational parameters (β = 0.35), the agent surfaces a balanced feed matching the user's logged affinity vectors while sprinkling in fresh context trends.
    =>When the diversity weight coefficient is doubled (β = 0.70), the system heavily penalizes over-represented hashtag nodes. For example, if a user aggressively clicks #Tech items, the system lowers the calculated utility values of neighboring #Tech entries and pushes alternative topics (like #Education or #Gaming) to top indexing slots.
--> Evaluation Matrix Observations: By comparing rankings against a pure engagement baseline side-by-side, the app visually proves that introducing a controlled diversity constraint (β > 0) successfully counters filter-bubble saturation, stabilizing long-term feed health at the cost of slight short-term click deviations.



