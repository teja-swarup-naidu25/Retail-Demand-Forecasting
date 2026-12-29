# Running and deploying the dashboard

## Local dashboard

1. Install dependencies and download the M5 files following the repository README.
2. Run `python run_project.py` from the project root.
3. Run `python -m streamlit run dashboard/app.py`.

## Streamlit Community Cloud

The Git repository should contain code and documentation only. The downloaded dataset, processed customer/product rows, fitted models and output reports are ignored by Git. A cloud deployment therefore needs the data and generated output assets provisioned separately. Do not commit the raw archive or all product-level forecasts to a public repository simply to make the app start.

## Production considerations

A real inventory deployment would need secure sales/inventory connectors, supplier lead-time distributions, business cost parameters, scheduled data refresh, monitoring, drift detection, access control and approval workflows. This project is a portfolio prototype, not a production service.
