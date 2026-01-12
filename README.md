Overview

In this project, I focused on improving the data preprocessing pipeline, specifically fixing incorrect handling of null values that were affecting model performance. Proper imputation and validation significantly improved model stability and learning quality. I retained XGBoost as the core model since it already performed best among existing options and aligns well with tabular churn data.

Additionally, I extended the workflow with an automated MLOps pipeline. This includes metric logging and a conditional deployment logic gate that compares the new model against a baseline production model. The pipeline only proceeds to deployment if the new model meets or exceeds the baseline F1-score threshold, ensuring safe and performance-driven model promotion.

How to Run

Clone the repository and install dependencies:

pip install -r requirements.txt


Run the automated pipeline script:

python advanced_model.py


The script performs preprocessing, training, evaluation, metric comparison, and conditional deployment automatically.

Assumptions & Limitations

The baseline model metrics are assumed to be stored locally (simulating a model registry).

Deployment is simulated as a packaging step, not a live production endpoint.

Dataset size is moderate; scalability considerations are out of scope.



Reflection (Coding Assistant Usage)

Using the coding assistant significantly helped me move faster, especially while refactoring preprocessing logic and structuring the MLOps pipeline. It was particularly useful for drafting boilerplate code for metric comparison, logging, and automation scripts. In a few cases, the assistant suggested generic solutions that required adjustment to fit the project’s data schema. The most value came from design guidance rather than exact code generation. Overall, it improved productivity while still requiring critical review and domain understanding.