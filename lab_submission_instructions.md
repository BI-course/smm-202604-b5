# Lab Submission Instructions

## Student Details and Individual Member Contributions

**Name of the team on GitHub Classroom:**

**Member 1:**

| **Details**                                                                                                                           | **Comment** |
|:--------------------------------------------------------------------------------------------------------------------------------------|:------------|
| Student ID: 165827                                                                                                                    |             |
| Name: Leo Gem                                                                                                                         |             |
| What part of the lab did you personally<br/>contribute to (provide a link to the<br/>branch(es)), and what did you learn from it? I adapted the lecturer's Gradio template into one app with four tabs for our exam-score regressor, fraud classifier, bank customer segmenter and pharmacy recommender. Each tab loads the saved .joblib and nothing is retrained. Blank optional exam fields go in as NaN, not None, and the clustering tab scales the inputs with the bundle's own scaler before K-Means. I published it on Hugging Face: https://huggingface.co/spaces/leojoegem/group-b5-model-demos, with the four model files next to app.py and Python 3.12 in the Space README. I checked the live Space against the same cases as the API (102.20 and 67.32, Fraudulent and Legitimate, Cluster 3 and Cluster 0, and Cold & Flu Syrup at confidence 0.864). What I learned: the free Gradio tier will not start unless the app has a small @spaces.GPU function, even though these models run on CPU, and the predictions only match when the library versions and input types are the same as training (scikit-learn 1.6.1, floats, and NaN for missing optional numbers). |             |

**Member 2:**

| **Details**                                                                                                                           | **Comment** |
|:--------------------------------------------------------------------------------------------------------------------------------------|:------------|
| Student ID : 166568                                                                                                                       |             |
| Name : Filana Choi                                                                                                                             |             |
| What part of the lab did you personally<br/>contribute to (provide a link to the<br/>branch(es)), and what did you learn from it? 
: I rewrote api.py to serve all four of our group's saved models: the Ridge exam-score regressor, the Decision Tree fraud classifier, the K-Means bank customer segmenter and the Apriori pharmacy recommender. All four load from their .joblib files and nothing is retrained. I added input validation with clear JSON error messages (400/404/405), a self-documenting /api/v1/models endpoint and a health check. I also re-saved the fraud classifier after finding it had been saved without being fitted end to end. The API is live at https://smm-202604-b5-api.onrender.com. Link to my branch: https://github.com/BI-course/smm-202604-b5/tree/api-endpoints
A saved model is only as reliable as the environment it's loaded into. A different scikit-learn version, or a pipeline that was never fitted end to end, quietly breaks predictions, so library versions have to match across local, Docker and the cloud. I also learned how Gunicorn and Nginx divide the work (application server vs. reverse proxy), and that the API's design and error handling are what make a model usable by other people.|
|

**Member 3:**

| **Details**                                                                                                                           | **Comment** |
|:--------------------------------------------------------------------------------------------------------------------------------------|:------------|
| Student ID 148532                                                                                                                        |             |
| Name Christian Wamae                                                                                                                          |             |
| What part of the lab did you personally<br/>contribute to (provide a link to the<br/>branch(es)), and what did you learn from it? 
I adapted the lecturer's Streamlit template into a four-tab app that serves our group's saved models: the student exam score regressor, the insurance fraud classifier, the bank customer segmenter and the pharmacy recommender. All four .joblib files load once from model/ using @st.cache_resource, and each tab has its own form. I deployed the app on Streamlit Community Cloud with the same pinned library versions as our API, and checked every tab against the expected test outputs (e.g. 102.2 for the regressor, Cluster 3 for the high-net-worth customer). What I learned: a model has to be served with the same library versions it was saved with (scikit-learn 1.6.1 here), or it may fail to load. I also learned that Streamlit re-runs the whole script on every click, which is why caching the model loading matters. Finally, the inputs must match what the pipeline was trained on: numbers as floats, and blank optional fields as NaN rather than None. Link to my branch: https://github.com/BI-course/smm-202604-b5/tree/streamlit-app* |             

**Member 4:**

| **Details**                                                                                                                           | **Comment** |
|:--------------------------------------------------------------------------------------------------------------------------------------|:------------|
| Student ID: 168262                                                                                                                        |             |
| Name: Taenecia Aloyo                                                                                                                             |             |
| What part of the lab did you personally<br/>contribute to (provide a link to the<br/>branch(es)), and what did you learn from it? I worked on the frontend-pages branch: https://github.com/BI-course/smm-202604-b5/tree/frontend-pages and built the web pages for our API using plain HTML, CSS and JavaScript: a home page and one page for each of our four models (exam score regression, fraud classification, bank customer segmentation and the pharmacy recommender). Each page sends the user's input to the API and shows the prediction. I added error handling: empty required fields are highlighted in red with a "Please fill in" message, the API's error messages are shown, and a message appears if the API can't be reached. I learned how a frontend talks to an API, and that the field names must match api.py exactly. I also learned to send blank optional values as null, to handle errors so users always see a clear message and to use Git branches and pull requests.
 |             |

**Member 5:**

| **Details**                                                                                                                           | **Comment** |
|:--------------------------------------------------------------------------------------------------------------------------------------|:------------|
| Student ID: 147890                                                                                                                        |             |
| Name: Rachael Sarah Kemunto                                                                                                                             |             |
| I pinned the library versions (scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6) to match the trained models. I ran the API in Docker with Gunicorn behind an Nginx HTTPS reverse proxy. I then deployed the same api.py to Render, reducing it to 2 preloaded workers to fit the free plan's memory, and it is live at https://smm-202604-b5-api.onrender.com. I also made a Postman collection for testing every endpoint. |             |

## Chosen Level of Difficulty

**Specify the chosen level of difficulty** (baseline, intermediate, or advanced): Advanced

## Video Demonstration

Submit the link to a short video (**not more than 10 minutes**) demonstrating your complete solution at whichever difficulty level you chose. Please ensure that the lecturer has rights to view the video.

At minimum, the video must show, in one continuous walkthrough:

1. `api.py` running **locally**, with a live request/response against each model endpoint you implemented.
2. If you attempted the Intermediate or Advanced tier: the same API running inside its **Gunicorn + Nginx Docker container**, reached through the reverse proxy, not the Flask development server.
3. If you attempted the Advanced tier: your **Hugging Face Space** and your **Streamlit Community Cloud app**, each opened live in a browser, with at least one prediction made on each tab, and your **Render**-hosted API answering a request from Postman or `curl`.

**Why this matters for grading:** free-tier public deployments are not guaranteed to still exist by the time this is graded. The video is treated as the authoritative record of what was actually working at submission time; a broken link at grading time is not penalized if the video clearly shows that deployment working.

Note that you are required to submit the link to the video and NOT the video itself. The video should NOT be uploaded to your repository—that would be a misuse of GitHub.

Link to the video: https://drive.google.com/drive/folders/1HQXFaUx7krNiQF4bfrv7DZ92zv_5nz3c?usp=sharing

## Public URLs

Fill in only the rows that apply to your chosen difficulty level (see Part C below). Leave a row blank if your tier does not require that deployment target.

| **Deployment target**                             | **URL** |
|:--------------------------------------------------|:--------|
| Render (the full `api.py`, all endpoints)         | https://smm-202604-b5-api.onrender.com        |
| Hugging Face Space (Gradio, one tab per model)    | https://huggingface.co/spaces/leojoegem/group-b5-model-demos |
| Streamlit Community Cloud app (one tab per model) | 
https://bi-course-smm-2026-streamlit-sharing-using-streamlitapp-lsgbna.streamlit.app/|

---

## Scenario

Across earlier labs, **your group** was assigned its own dataset and trained your own models for four distinct tasks:

1. A **regression** task
2. A **classification** task
3. A **k-Means clustering** task
4. An **Apriori association-rule mining** task

Different groups worked with different datasets and, in some cases, different algorithms for each task -- there is no single shared reference repository or model list for the whole class. Wherever this document refers to "your regressor," "your classifier," "your clustering model," or "your recommender," it means **whichever model your own group already trained and saved for that task**, not a specific named algorithm.

You are now required to build a single Flask API (`api.py`) that serves **your own group's four models**, loaded from disk (never retrained inside `api.py`), and to demonstrate that API running correctly across a growing number of deployment surfaces depending on the difficulty tier you choose.

### Part A: Regression and Classification

- Locate the trained regression and classification model files your group produced and saved in your earlier labs on Regression and Classification.
- Update [api.py](api.py) to include end-points that load these two models from disk and serve predictions from them.

### Part B: Clustering and Association Rule Mining

- Locate the trained clustering model and the association rules your group produced and saved in your earlier labs on Clustering and Association Rule Mining.
- Update [api.py](api.py) to include end-points that:
  - Load the clustering model from disk and predict which cluster a new client belongs to
  - Load the association rules from disk and recommend products based on them

**Note 1:** **`api.py` is NOT production-grade as it is.** It is only meant for demonstration purposes. Scalability and security must be taken into consideration before deploying an API in a production environment.

**Note 2:** Some students often treat the API as an afterthought, focusing only on training ML models. In practice, **the API is the product** -- it is how others interact with your model. The "hidden" learning here is that the delivery mechanism (API design, usability, error handling, and even documentation) often matters more to stakeholders in the industry than the models themselves.

### Part C: Deployment Breadth (Read Before Choosing Your Tier)

All three tiers below ask you to serve **the same four models** (your regressor, your classifier, your clustering model, your recommender) from **one, unmodified `api.py`**. The model files and the Flask routes do not change between tiers -- only how many different places that one working API is shown to run correctly.

**Baseline (Required):**

- Update `api.py` to serve **at least three of your four** models, loaded from disk.
- Run and demonstrate `api.py` **locally** with Flask's development server, with a successful request against each implemented endpoint.

**Intermediate (Recommended):**

- Update `api.py` to serve **all four** of your models, loaded from disk.
- Dockerize your Flask API using **Gunicorn**, and place it behind an **Nginx** reverse proxy (see the reverse-proxy lab notes for the full Docker Compose setup).
- Deploy the same, unmodified `api.py` to **Render**, and demonstrate a real request against it from outside your own machine (cURL or Postman).

**Advanced (Optional):**

- Everything required for Intermediate, plus:
  - Create a web page (or pages) using Basic HTML, CSS, and Vanilla JavaScript that demonstrates the use of the API
  - Implement basic error handling (e.g., missing inputs)
  - Build **one Gradio app with a tab per model** (all four of your models) and publish it as a **Hugging Face Space**
  - Build **one Streamlit app with a tab per model**, covering the same four models, and publish it on **Streamlit Community Cloud**
  - All deployment targets -- local, Dockerized/Nginx, Render, Hugging Face, and Streamlit -- must serve models loaded **from the same trained artifacts**; retraining different models per platform does not satisfy this requirement

Why this is production-relevant beyond the model itself:

- **Portability:** the same container image and the same trained artifacts run unmodified on your laptop, inside Docker, and on a managed cloud host.
- **Consistency:** no "but it works on my machine" gap between what you demo locally and what a domain expert sees on a public URL.
- **Separation of concerns:** a REST API (Render), a no-code demo UI (Hugging Face/Streamlit), and your own frontend (the Advanced-tier HTML pages) are three different ways of exposing the *same* underlying models to three different kinds of user -- a developer integrating your API, a non-technical domain expert validating it, and an end customer.

---

## Marking Guide

Refer to the marking guide available here: [lab_submission_marking_guide.md](lab_submission_marking_guide.md)
