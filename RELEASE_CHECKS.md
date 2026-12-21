# v1.5.0 release status

- Python compilation: passed.
- Five targeted quality-control and USGS parsing tests: passed (pytest).
- Live USGS API v1 checks: station 08057000 metadata; 3,653 daily records over January 2015 through December 2024, 120 months at 100% coverage; 50 nearby stream stations returned for the Dallas search center.
- Streamlit AppTest: initialized with locally mocked station metadata, selected the archived USGS sample, completed Fast mode with 120 historical months, six forecast months, and 12 holdout months. Monthly quality and download controls rendered.
- Forecasting, evaluation and visualization source modules are unchanged relative to v1.4.7.
- NASA retrieval requires the deployment's existing Earth Engine credentials. No live NASA call, real browser testing, advanced rolling validation rerun, or deployment was performed. This release is not evidence of forecast skill at other locations.
- Existing Streamlit width parameters produce deprecation notices in the installed Streamlit version but did not prevent the test workflow. The existing minimum dependency version is preserved.
