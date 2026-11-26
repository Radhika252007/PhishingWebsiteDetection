# Phishing URL Checker

The Streamlit app fetches a submitted public HTTP/HTTPS page, extracts URL and
HTML features, and runs the project's Logistic Regression model. It does not
execute scripts in the target page. `URLSimilarityIndex`,
`TLDLegitimateProb`, and `URLCharProb` are excluded because they cannot be
recreated reliably from a live URL and page; URL similarity was also unusually
predictive of the label in the training data. `LetterRatioInURL`,
`LineOfCode`, and `LargestLineLength` are also
excluded because their dataset definitions do not reliably match URL parsing
and HTML formatting in live pages.

For redirected URLs, URL features come from the originally submitted URL while
page features come from the fetched destination. The app displays both URLs so
redirects to unrelated domains remain visible to the classifier and user.

## Run locally

From the repository root, install `requirements.txt`, train the model, and
launch the app:

```powershell
python -m pip install -r requirements.txt
python -m src.train_model
python -m streamlit run app/streamlit_app.py
```

For deployment, use Python 3.10 or later, include the repository's processed
training CSV during the model-build step, and deploy the generated
`app/model.joblib` together with the app and its pinned dependencies.

The extractor uses heuristic definitions for several dataset fields. The
training dataset's reported scores do not establish accuracy on features
extracted from live pages; evaluate on independently labeled URLs processed
through this same app before relying on predictions. The displayed score is a
model estimate, not a calibrated real-world probability.
