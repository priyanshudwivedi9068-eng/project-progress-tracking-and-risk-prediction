# Phase 2: Dataset Research, Verification & Comparison Report

**Date:** 2026-12-14  
**Scope:** Multi-platform evaluation of 12 candidate project-management, software delivery, agile sprint, and effort/schedule datasets prior to ML upgrade.

---

## 1. Candidate Datasets Investigated (12 Sources Across 6 Platforms)

| # | Dataset Name | Platform & URL / Identifier | Records × Features | Target Variable(s) | Missing % | License | Data Origin | Progress Suitability | Delay Suitability | Risk Suitability | Score (/10) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Jira Sprint Delivery (`ma-pmo/jira-sprint-delivery`)** | Hugging Face (`https://huggingface.co/datasets/ma-pmo/jira-sprint-delivery`) — sourced from Zenodo Public Jira (`10.5281/zenodo.15719919`) | `sprints`: 5,117 (3,581 train / 1,536 test) × 25; `midpoint`: 93,039 × 36 | `done_share`, `sprint_complete > sprint_end` (40.7% train / 39.8% test delayed), `carried_over_share` | **0.0%** | CC-BY-4.0 | **Real-World** (Apache, RedHat, MongoDB, Spring, Jira) | **Excellent** (mid-sprint → final `done_share`) | **Excellent** (real `sprint_complete > sprint_end` & carryover) | **High** (board history, load, unassigned, age) | **9.6** |
| 2 | **SiP Commercial Agile Tasks (`Derek-Jones/Software-estimation-datasets/SiP`)** | GitHub (`https://github.com/Derek-Jones/Software-estimation-datasets/tree/master/SiP`) | 12,299 tasks across 20 commercial projects × 17 (+ 4 date cols) | `HoursActual`, Effort Overrun (`HoursActual > HoursEstimate`: 38.14%), `CompletedOn - StartedOn` | 0% core (`AuthorisedByID` 65.3%, `CompletedOn` 21.0%) | Public research archive | **Real-World** (commercial software firm) | **High** (task status & date timelines) | **Excellent** (real effort/duration overrun) | **High** (developer load, priority, category) | **9.0** |
| 3 | **Jira Project Flow (`ma-pmo/jira-project-flow`)** | Hugging Face (`https://huggingface.co/datasets/ma-pmo/jira-project-flow`) | 590 projects × 8 weekly time-series arrays | Weekly `created`, `resolved`, `open` issue trajectories | **0.0%** | CC-BY-4.0 | **Real-World** (16 Jira instances) | **Excellent** (longitudinal velocity & backlog) | **Medium** (backlog growth signal) | **High** (slowdown & WIP surge) | **8.8** |
| 4 | **Jira Issue Duration (`ma-pmo/jira-issue-duration`)** | Hugging Face (`https://huggingface.co/datasets/ma-pmo/jira-issue-duration`) | 578,245 issues (404,771 train / 173,474 test) × 25 | `duration_days`, `resolved_in_window` | **0.0%** | CC-BY-4.0 | **Real-World** (915 projects, 2002–2021) | **Medium** (task duration) | **High** (SLA / window miss) | **High** (`blocked_by`, `project_wip`) | **8.6** |
| 5 | **Jira Release Forecast Backtest (`ma-pmo/jira-release-forecast-backtest`)** | Hugging Face (`https://huggingface.co/datasets/ma-pmo/jira-release-forecast-backtest`) | 1,440 release snapshots × 55 | `actual_done`, `actual_share`, `release_date` | Verified low | CC-BY-4.0 | **Real-World** (Jira releases) | **High** | **High** | **Medium** | **8.4** |
| 6 | **China Software Effort (`china.arff`)** | GitHub (`Derek-Jones/Software-estimation-datasets/china.arff`) / PROMISE | 499 projects × 19 | `Effort`, `Duration` | **0.0%** | Open academic | **Real-World** (Chinese software orgs) | **Medium** (duration/effort) | **Low** (no planned baseline) | **Medium** | **7.4** |
| 7 | **Desharnais / Maxwell / NASA93 / COCOMO-81** | GitHub (`Derek-Jones/Software-estimation-datasets`) / Zenodo | 81 / 62 / 93 / 63 projects | `Effort`, `Length` | **0.0%** | Open academic | **Real-World** (historical benchmarks) | **Low–Medium** (small sample sizes) | **Low** | **Medium** | **6.8** |
| 8 | **Agile Scrum Sprint Velocity (`RandulaKoralage/AgileScrumSprintVelocityDataSet`)** | GitHub (`https://github.com/RandulaKoralage/AgileScrumSprintVelocityDataSet`) | 4 open-source projects (Spring XD, Mesos, Aurora, UserGrid) | Sprint velocity & story points | Unverified per-file | No SPDX license | **Real-World** (Jira/Greenhopper) | **Medium** (covered more cleanly by #1) | **Medium** | **Low** | **6.7** |
| 9 | **Project Management Risk Raw (`ka66ledata/project-management-risk-raw`)** | Kaggle (`https://www.kaggle.com/datasets/ka66ledata/project-management-risk-raw`) | 4,000 projects × 51 | `Risk_Level` (`Low`, `Medium`, `High`, `Critical`) | Partial (`Tech_Environment_Stability` 65.5%, `Change_Control` 19.5%) | Kaggle open | **Simulated / Synthetic** | **Low** (no task progress) | **High** (schedule/budget risk) | **High** (51 enterprise risk features) | **7.6** |
| 10 | **Enterprise Agile Sprint Risk (`revanthtambisetty/...`)** | Kaggle | 15,000 records × 38 | `sprint_outcome`, `delivery_risk_probability`, `completed_story_points` | 0% predictors | Kaggle open | **Synthetic** | **Medium** | **Medium** | **Medium** | **7.0** |
| 11 | **The Public Jira Dataset (Direct Zenodo Record `15719919` / `15729729`)** | Zenodo (`https://zenodo.org/records/15729729`) | 5.8 GB zip / 727k issues | Raw Jira changelogs | N/A (blocked) | CC-BY-4.0 | **Real-World** | **High** | **High** | **High** | **Blocked (HTTP 403)** |
| 12 | **Simulated Project Risk & Earned-Value Dataset / SETAP** | Mendeley Data / UCI (`SETAP`) | ~1,000 EVM trajectories / student team intervals | `CPI`, `SPI`, end delay / team performance | Varies | Academic | **Simulated (Mendeley) / Student Teams (UCI)** | **Medium** | **Medium** | **Medium** | **6.4** |

> **Blocked Source Documentation:** Direct automated requests to Zenodo API (`https://zenodo.org/api/records/15729729`) returned `HTTP Error 403: Forbidden`. Per project rules, we used the official **CC-BY-4.0** Hugging Face distribution (`ma-pmo/jira-sprint-delivery`, `ma-pmo/jira-project-flow`, `ma-pmo/jira-issue-duration`) derived directly from Zenodo Record `15719919` (`10.5281/zenodo.15719919`).

---

## 2. Selected Real-World Datasets & Integration Strategy

To eliminate synthetic-only modeling while avoiding invalid merging of incompatible industries/targets, we adopt a **Multi-Domain Separate-Model + Common Canonical Schema** architecture:

1. **Primary Real-World Agile & Project Delivery Dataset (`ma-pmo/jira-sprint-delivery`, CC-BY-4.0):**
   - **Why Selected:** 100% authentic open-source software project history (2012–2021), zero missing values, built-in **chronological split** (`2012–2020` train vs `2020–2021` test) AND `board_id` grouping so snapshots from the same board/sprint never leak across splits.
   - **Midpoint → Outcome Alignment (Zero Target Leakage):** Midpoint snapshots (`midpoint/train.parquet` [60,728 rows] & `midpoint/test.parquet` [32,311 rows], aggregated to **sprint-level snapshots** strictly at `as_of`, halfway through the sprint) predict:
     - **Model 1 (Progress Prediction):** Final sprint `done_share * 100` (`0–100%`) using mid-sprint pace (`sprint_done_share_so_far`, `sprint_started_share`, `sprint_open_share`, `days_left_in_sprint`, `sprint_length_days`, `board_prior_completion_rate`, `assignee_load`, `status_changes_since_start`, etc.).
     - **Model 2 (Delay Prediction):** Real sprint delay / schedule slip (`sprint_complete > sprint_end` OR significant carryover) using strictly mid-sprint observable features.
2. **Primary Real-World Commercial Effort & Task Overrun Dataset (`Derek-Jones/SiP`, 12,299 tasks / 20 commercial projects):**
   - **Why Selected:** Real commercial developer hour estimates vs actuals (`HoursEstimate` vs `HoursActual`) and real task start/completion dates (`EstimateOn`, `StartedOn`, `CompletedOn`).
   - **Validation:** Grouped by `ProjectCode` (`GroupKFold`) to evaluate generalization to unseen commercial projects.
3. **Real-World Historical Flow Dataset (`ma-pmo/jira-project-flow`, 590 Jira projects, CC-BY-4.0):**
   - **Why Selected:** Weekly `created`, `resolved`, and `open` time-series for real historical velocity, burn-up curves, and slowdown detection analytics.
4. **Canonical Multi-Domain Schema & Supplementary Datasets:**
   - All datasets preserve `origin_dataset`, `origin_record_id`, and `is_real_world` flags.
   - `ka66ledata/project-management-risk-raw` (4,000 records) remains clearly labeled as a **simulated multi-industry governance benchmark** for budget/executive risk experiments and is **never** mixed into real-world accuracy claims.
