# AI-LAB results: scale, reports and quarantine

Raw outputs (.txt summary and .csv, one row per run) of service/scripts/scale_and_reports.py, run on the AAU AI-LAB cluster with the jobs in cluster/.
They are the source of the scale, reports and quarantine tables in the report (Tables 7.10-7.12 and Appendix A.7-A.10).

File names: scale_* guard calls with and without sharing, reports_* missed attacks with different shares of reported attacks, quarantine_* wrong reports with and without the quarantine, entry_test.txt the small entry test before the full run.
pg2 = Prompt Guard 2, pa = ProtectAI, stub = stub guard, the number = share of repeated prompts (30 or 70), nopool = without the extra pool of harmless prompts, min3 = quarantine of 3 applications.
