# HireLens Model Card v3.2

## Intended use
Ranks applications for recruiter review. It is not intended to make hiring decisions on its own.

## Inputs
The ranking model receives work history, skills, education and certifications. A preprocessing step removes candidate name, photo and date of birth before the model sees an application.

## Performance
On a held-out set of 4,000 English-language applications, agreement with recruiter shortlisting was 87.4%. On German and French applications agreement was 81.0%.

## Languages
The parser and ranking model are validated for English, German and French. Spanish support is in beta and has not been evaluated.

## Explanations
Each ranked application shows the top five factors that raised or lowered its score.

## Retraining
The model is retrained twice a year, in March and September. Each release is re-evaluated on the held-out set before deployment.
