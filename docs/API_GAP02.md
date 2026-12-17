# GAP-02 backend API

Request and response shapes for GAP-02, including assignment-based authorization.
Behind the platform proxy every path is prefixed with `/api`.

## Conventions

- Authentication is unchanged (bearer token). "Advisor" below means advisor or admin.
- New errors: `{"detail": {"code": "...", "message": "<Vietnamese>"}}`. Request validation
  errors are FastAPI's default 422 (`detail` is a list; its messages are partly English, so
  do not show them to users). Existing queue filter errors stay `400` with a string `detail`.
- Missing data is `null` (JSON) or `Không có dữ liệu` (CSV), never `0`.
- Every response carries `X-Request-ID`. A safe incoming value (`[A-Za-z0-9._-]{1,64}`) is
  echoed. CORS exposes `X-Request-ID` and `Content-Disposition`.
- Database unreachable: `503` with `detail.code = "DATABASE_UNAVAILABLE"`.
- `{student}` means `/predictions/{code_module}/{code_presentation}/{student_key}`.
- `StudentRef` = `{"code_module", "code_presentation", "student_key"}`.
- Timestamps are ISO 8601 UTC. "Today" for follow-ups is the date in UTC+7.
- No `DELETE` methods (CORS allows GET, POST, PUT).

## A1 assignments

The current assignment grants an advisor access to the student profile identified by the
combination of module, presentation and pseudonymous student key.

| Method and path | Who | Request | Response |
|---|---|---|---|
| `GET /assignments/advisors` | admin | - | `{"items":[{"user_id","full_name","email"}]}` |
| `GET /assignments/unassigned` | admin | `code_module, code_presentation, limit (50, max 500), offset` | `{"items":[StudentRef],"total","limit","offset"}`; no risk data |
| `PUT /assignments` | admin | `{"advisor_id": int, "students":[StudentRef]}` (1-500) | `{"advisor_id","assigned": int}` |
| `POST /assignments/remove` | admin | `{"students":[StudentRef]}` | `{"removed": int}` |
| `GET /assignments` | advisor | query `advisor_id, code_module, code_presentation, student_key, limit (50, max 500), offset` | `{"items":[Assignment],"total","limit","offset"}` |

`Assignment` = `StudentRef` + `{"advisor_id","advisor_name","assigned_by","assigned_at"}`.
Assigning a student profile again replaces its advisor. Advisor assignment lists always
use the authenticated advisor's ID, including when filtered by `student_key`.
Open interventions transfer to the newly assigned advisor; their original `advisor_id`
remains the author. Assignment audit entries record both the previous and new advisor.
Automatic assignment is enabled by default (`AUTO_ASSIGNMENT_ENABLED=false` disables it).
At startup, after confirmed rescoring, and every 30 seconds for externally added predictions,
unassigned profiles are assigned in profile-key order to the active advisor with the fewest
assignments, breaking ties by user ID. Existing assignments remain unchanged. Automatic
assignments have an `assignment_auto` audit entry with a null actor; because `assigned_by`
is required by the existing schema, it contains the receiving advisor's ID for these rows.
Errors include `ADVISOR_NOT_FOUND` 404, `PREDICTION_NOT_FOUND` 404,
`ASSIGNMENT_CONFLICT` 409 and `FORBIDDEN` 403.

Advisor prediction lists, stats, priority lists and queue CSV exports always apply the
assignment filter. They accept `assigned=me` for compatibility. Admins can use that parameter
to filter to their own assignments. Other values return `400 INVALID_ASSIGNED_FILTER`.

### Student activity chart

`GET {student}/activity` is available to the assigned advisor and admins. Other advisors
and managers receive 403. The existing activity fields remain available; the response also
contains `class_size`, `days` (one `{day, clicks, class_p25, class_median, class_p75}` entry for each day −14–27), and `summary`
(`clicks`, `class_median_clicks`, `days_active`, `class_median_days_active`, `avg_score`,
`class_median_avg_score`, `submitted`, and `due`). Summary counts use days 0–27 inclusive;
average scores use scored submissions made in that window for assessments due in the window.
Each week includes `class_p25`, `class_median`, `class_p75`, and
`class_median_days_active`. Percentiles use linear interpolation. Submissions include
`class_median_score`. Class activity statistics include all enrolled students, including
those with no clicks. Class values are null when fewer than 10 students are enrolled;
score medians are also null when no qualifying scores exist. Presentation aggregates are
cached in each backend process. Restart the process after replacing the source CSV files.
`summary.clicks_w12` and `clicks_w34` count clicks in days 0–13 and 14–27,
respectively; `class_median_clicks_w12` and `class_median_clicks_w34` are their class
medians. Each `activity_breakdown` entry includes `class_median_clicks` for that category
across days −14–27. `clicks_percentile` and `avg_score_percentile` are 0–100 and count
the share of students strictly below the student's value. Clicks use all enrolled students;
score percentiles use only students with qualifying scores and are null without an individual
score. All comparisons are null for classes with fewer than 10 enrolled students.
If a required activity CSV is missing or unreadable, the endpoint returns 503 with
`detail.code = "ACTIVITY_DATA_UNAVAILABLE"`.

## A2 interventions

- `POST {student}/interventions` -> `201 Intervention`
- `GET {student}/interventions` -> `{"items":[Intervention],"total"}` (newest first)
- `PUT {student}/interventions/{intervention_id}` -> `Intervention` (partial update; creator
  or admin only)

Create body: `{"channel", "status", "note"?, "outcome"?, "outcome_code"?, "follow_up_date"?: "YYYY-MM-DD",
"needs_support"?, "main_barrier"?, "support_given"?, "source"?}`.
Update body: any subset, at least one field; `channel` and `status` cannot be `null`.

- `channel`: `email | phone | in_person | online_meeting | other`
- `status`: `planned | contacted | no_response | closed`
- `source`: `list | manual`; defaults to `list` for existing clients. Send `manual` only
  when adding a student outside the priority list through UC-10. Source is fixed on creation.
- `outcome_code`: `resolved | referred | declined | withdrawn | other`; required when
  closing a case, with a nonempty `outcome` for `other`. A newly supplied follow-up date
  must not be in the past in UTC+7; editing an unrelated field on an older case is allowed.
- `note`, `outcome`: up to 2000 characters
- Advisor observations, each optional with one preset value; `null` clears it:
  - `needs_support`: `yes | no | unclear`
  - `main_barrier`: `work | course_difficulty | technical | motivation | health_family | other`
  - `support_given`: `reminder | study_guidance | extension | referral`

Only the category is stored. `health_family` is sensitive. The observations are not model
inputs, are not in any CSV or ML export, and are not written to audit rows.

`Intervention` = `StudentRef` + `{"source": "list|manual", "intervention_id","advisor_id","advisor_name","channel",
"note","status","outcome","outcome_code","follow_up_date","contacted_at","created_at","updated_at",
"needs_support","main_barrier","support_given"}`.
`contacted_at` (`null` until then) is set the first time the status is `contacted` and never
changes afterwards.

Priority-list entries include `cutoff_day`, `scored_at`, `last_deferral`, and
`last_assessment`; the last two refer only to the current prediction run. A disagreement
suppresses a student from the contact candidates for that run. Due follow-ups remain visible.
Advisor queue CSV excludes the prediction label, score, threshold, uncertainty and model version. Rescoring and
rescore history require admin access.
Errors: `PREDICTION_NOT_FOUND` 404, `INTERVENTION_NOT_FOUND` 404,
`INTERVENTION_OWNER_REQUIRED` 403.

## E1 follow-ups

`GET /follow-ups?days_ahead=0` (0-90) -> my not-closed interventions with a follow-up date up
to today + `days_ahead`, oldest first. For advisors, these interventions must also belong
to currently assigned student profiles.
`{"items":[Intervention + {"due_state":"overdue|due_today|upcoming"}],"total","overdue",
"due_today","today"}`.

## A3 queue export

`GET /predictions/export.csv?status&code_module&code_presentation&order_by&assigned=me`
-> `text/csv` attachment (UTF-8 with BOM), same filters and order as the queue. Columns:
Admin columns: `Mã học phần, Đợt học, Mã sinh viên, Trạng thái, Điểm rủi ro, Ngưỡng,
Độ bất định, Dự đoán, Lý do cần xem lại, Phiên bản mô hình, Thời điểm chấm điểm,
Cố vấn phụ trách`. Advisor columns: `Mã học phần, Đợt học, Mã sinh viên, Trạng thái,
Lý do cần xem lại, Thời điểm chấm điểm, Cố vấn phụ trách`.
More than 50000 rows: `400 EXPORT_TOO_LARGE`. Cells a spreadsheet could read as a formula are
prefixed with `'` (all CSV exports).

## Assessment days

`GET {student}/trajectory` includes `assessment_days`, a sorted list of distinct
relative assessment dates from the configured OULAD `assessments.csv` for the
student's module and presentation. It is empty when the file or dates are unavailable.

The user seeding command continues to require `SEED_ADVISOR_*` and `SEED_ADMIN_*`.
Optional `SEED_ADVISOR_B_*`, `SEED_ADVISOR_C_*`, and `SEED_MANAGER_*` each use
`EMAIL`, `NAME`, and `PASSWORD`; email and password are required when an optional
account is configured. Provide passwords through the environment. Repeated runs do
not modify existing accounts unless `SEED_FORCE` is enabled.

## E3 advisor assessment

- `POST {student}/assessments` body `{"verdict":"agree|disagree","reason_code"?,"reason"?}`
  -> `201 Assessment`. `disagree` requires `reason_code`: `not_at_risk | valid_circumstance |
  data_incomplete | already_supported | other`. `reason` (free text, max 2000) is required
  only for `other`. `agree` must not carry a `reason_code` (422). **This is a breaking
  change**: a `disagree` with only `reason` is now rejected.
- `GET {student}/assessments` -> `{"items":[Assessment],"total"}` (newest first)
- `GET /assessments/export.csv?code_module&code_presentation` (admin) -> all assessments

`Assessment` = `StudentRef` + `{"assessment_id","advisor_id","advisor_name","verdict",
"reason_code","reason","prediction_run_id","model_version","risk_score","created_at"}`.
`reason_code` is `null` for `agree` and for rows recorded before reason codes existed. The CSV
export adds it as the last column, `Mã lý do`.
Append-only. Assessments are never used automatically as training labels.

## E4 feedback (admin only)

Both accept `code_module` and `code_presentation`.

`GET /feedback/summary`:

```text
{
  "generated_at", "min_group_size": 10,
  "assessments": {
    "overall": Group,
    "by_module": [{"code_module"} + Group],
    "by_risk_band": [{"risk_band","risk_band_label"} + Group],
    "by_module_and_risk_band": [{"code_module","risk_band","risk_band_label"} + Group]
  },
  "disagreement_reasons": {"total", "items": [{"code_module","risk_band","reason_code","reason",
                                                "created_at"}]},
  "brief_decisions": {"accept","reject","edit"},
  "interventions": {"total","by_status": {status: count},"by_channel": {channel: count},
                    "with_outcome"}
}
Group = {"total","agree","disagree","agree_rate","disagree_rate"}
```

- Rates are fractions 0-1 and `null` when `total < 10`; always show the counts.
- Only the latest assessment per advisor, student and prediction run is counted.
- `risk_band` (at assessment time): `at_or_above_threshold`; `near_threshold` (within 0.15
  below it, as in the frontend risk bar); `below_threshold`; `unknown`.
- Reasons: newest first, at most 200; `total` counts all.
- `outcome` is free text, so only the number of records that have one is reported.

`GET /feedback/export.csv` -> columns `Loại phản hồi, Thời điểm, Mã học phần, Đợt học,
Mã sinh viên, Mã người thực hiện, Mức rủi ro, Giá trị, Lý do, Mã lý do`; one row per assessment, brief
accept/reject/edit and intervention. The only free text is the assessment reason, as stored.

## Feedback loop

Feedback is used to evaluate the model, not advisors. Nothing here retrains, relabels,
re-scores or changes the queue or priority list. A contacted student's result is affected by
that contact, so it must not be read as a plain correct/wrong label.

### "Not handled" (advisor or admin)

- `POST {student}/deferrals` body `{"reason_code":"overloaded|already_supported|not_needed"}`
  -> `201 Deferral`
- `GET {student}/deferrals` -> `{"items":[Deferral],"total"}` (newest first)

`Deferral` = `Record` + `{"deferral_id","reason_code"}`. Append-only.
`Record` = `StudentRef` + `{"advisor_id","advisor_name","prediction_run_id","model_version",
"risk_score","threshold","prediction_status","created_at"}`; the prediction fields are the
values when the record was made.

### Students the model did not flag (advisor or admin)

- `POST {student}/manual-flags` (no body) -> `201 Record + {"flag_id"}`
- `GET {student}/manual-flags` -> `{"items":[...],"total"}` (newest first)

Records a student the advisor thinks the model missed. Advisors can only add students
assigned to them. Errors: `STUDENT_ALREADY_FLAGGED` 409 (the prediction is `scored` with
`risk_score >= threshold`); `MANUAL_FLAG_EXISTS` 409 (this advisor already added the student
for this prediction run); `PREDICTION_NOT_FOUND` 404.

### POST /outcomes/replay (admin): final results, simulated

Body `{"code_module","code_presentation"}`. The MVP has no real end-of-term feed, so it
replays `final_result` from OULAD `studentInfo.csv` (`OULAD_DATA_DIR`). Response:

```text
{"code_module","code_presentation","source":"oulad_replay","simulated":true,
 "created","updated","without_result"}
```

- Only students with a prediction are stored. `without_result` counts those with no usable
  value (`Distinction | Pass | Fail | Withdrawn`) in the file.
- Safe to repeat: a changed `final_result` is updated. The stored prediction is the one at
  the first import and is not replaced, so import before rescoring the next term.
- Errors: `503` when `OULAD_DATA_DIR` or the file is missing or unreadable;
  `OUTCOME_CONFLICT` 409 for two imports at once.
- Anything built from these rows must say that they are simulated.

### GET /observations/summary (admin and manager)

No query parameters (a manager request with any is `403`).

```text
{
  "generated_at", "min_group_size": 10,
  "by_module": [{"code_module",
                 "needs_support": Field|null, "main_barrier": Field|null,
                 "support_given": Field|null}]
}
Field = {"students", "counts": {value: count}}
```

- Each student profile counts once per field, with the value of their newest intervention
  that has one.
- A field is `null` when fewer than 10 students in the module have a value; a module with
  no visible field is omitted. There are no cross-module totals.
- If any category count is below 10, including zero, all category counts for that field
  are `null`; the student total remains visible. This applies to managers and admins.

### GET /feedback/ml-export (admin): input for the offline ML report

Optional `code_module`, `code_presentation`. `Cache-Control: no-store`.

```text
{
  "schema_version": "feedback-ml-export.v1", "generated_at",
  "assessments":  [Prediction + {"verdict","reason_code","created_at"}],
  "deferrals":    [Prediction + {"prediction_status","reason_code","created_at"}],
  "manual_flags": [Prediction + {"prediction_status","created_at"}],
  "outcomes":     [Prediction + {"prediction_status","final_result","source","simulated",
                                 "contacted"}]
}
Prediction = StudentRef + {"prediction_run_id","model_version","risk_score","threshold"}
```

- No advisor names or ids, no free text and no advisor observations.
- Assessments: the latest per advisor, student and prediction run.
- `contacted`: the student has an intervention with `contacted_at`. Report outcomes
  separately for contacted and not contacted students.
- The report must not show rates for groups under 10 samples. Feedback never becomes a
  training label automatically.
- More than 50000 records in total: `400 EXPORT_TOO_LARGE`.

### Feedback summary and offline report

`GET /feedback/summary` (admin) accepts `code_module` and `code_presentation` and
adds `deferrals: {total, by_reason}` and `manual_flags: {total}` to the existing
summary. Counts include all matching records.

`GET /feedback/report` (admin) reads the `feedback-report.v1` JSON file configured
by `MONITORING_FEEDBACK_REPORT`. When available, the response contains `available`,
`schema_version`, `min_group_size`, `notes`, and `models`. An unset path, missing
file, or invalid file returns `available: false` with a `reason` and message, as in
monitoring. The report is produced manually by the ML pipeline; no scheduling is added.

### Audit log filters

`GET /audit-logs` (admin) supports `user_id`, `student_key`, `from`, `to`, and
`offset`, in addition to the existing `action`, `entity`, and `limit`. Times are
ISO 8601 and both bounds are inclusive. `student_key` matches the audit entity ID
or the top-level payload student key. `total` is the count before pagination and
the response includes `offset`.

## F5 risk trajectory

`GET {student}/trajectory` (advisor):

```text
{
  "code_module","code_presentation","student_key",
  "points": [{"cutoff_day","week","risk_score","threshold","status","model_version","scored_at"}],
  "trend": "rising|falling|flat|unknown",
  "trend_delta": number|null
}
```

`points` has one item per stored row of the student, ordered by `cutoff_day` (any day; the
weekly stream writes days 13, 27, 34, 41, 48, 55). Days without a row are not padded, so the
array can be empty. `week` is `cutoff_day // 7 + 1` (13 → 2, 27 → 4, 34 → 5): use
`cutoff_day` as the x axis. The trend compares the latest point with `status = "scored"` to
the previous one; `flat` when the difference is at most 0.05; `unknown` with fewer than two.

`POST {student}/rescore` returns 409 with `detail.code =
"rescore_requires_day_27_and_threshold"` and a Vietnamese `detail.message` when the stored
prediction's `cutoff_day` is not 27 or it has no threshold.

Table `ml_risk_trajectory` (written by the ML batch job, read by the API): `code_module`,
`code_presentation`, `student_key`, `cutoff_day` (together the primary key), `risk_score`
(nullable), `threshold` (nullable), `status`, `model_version`, `scored_at`.

## Live data stream (admin)

`GET /admin/stream`:

```text
{
  "service_online": bool,          // stream_status.heartbeat_at younger than 30 s
  "current_day": int|null,
  "days": [{"sim_day","sim_week","events","clicks","active_students","updated_at"}],
  "runs": [{"id","cutoff_day","sim_week","status","scored","risk_up","risk_down",
            "drift_decision","max_psi","finished_at"}],
  "commands": [{"id","action","status","requested_by","requested_at","finished_at","message"}]
}
```

`days` is ordered by `sim_day`, `runs` by `id`, `commands` newest first (last 10). Run
`status` is `ok|quarantined|failed`.

`POST /admin/stream/commands` with `{"action": "next_week"|"rescore"|"restore"}` returns 202
and the queued command (`status: "pending"`), or 409 `detail.code =
"stream_command_in_progress"` while one is `pending` or `running`. The POST is audited as
`stream_command`. The stream service (role `lg_ml_writer`) writes the `stream_*` tables and
moves a command to `running`, then `done` or `failed`.

## F6 weekly priority list

`GET /priority-list?assigned=me&code_module&code_presentation`:

```text
{
  "generated_at","today",
  "items": [{"rank","category": "follow_up_due|not_recently_contacted",
             "code_module","code_presentation","student_key","status","risk_score",
             "threshold","trend","follow_up_date","last_contact","reasons": ["<Vietnamese, max 2>"]}],
  "follow_up_total",
  "needs_review": {"total","items": [{"code_module","code_presentation","student_key","status",
                   "review_reason","risk_score": null,"threshold","trend","last_contact","reasons"}]}
}
```

Order:

1. `follow_up_due`: students with a not-closed intervention of mine whose `follow_up_date` is
   today or earlier (oldest first). Suppression below does not apply. A closed record never
   puts a student here.
2. `not_recently_contacted`: other `scored` students by risk score; at exactly equal scores a
   rising trend ranks first.

Suppression (list 2 and `needs_review`) looks only at the student's latest intervention (most
recently created, by any advisor, same module and presentation):

| Latest intervention | Not listed |
|---|---|
| `contacted` | for 7 days from `contacted_at` |
| `no_response` | for 2 days from when that status was set |
| `closed` | only while `contacted_at` is within the last 7 days |
| any not-closed record with a future `follow_up_date` | until that date |
| `planned` without a date | never (listed, with a reason saying contact is planned) |

Editing a record without changing its status does not restart either window. The windows are
`PRIORITY_CONTACTED_SUPPRESS_DAYS` (default 7) and `PRIORITY_NO_RESPONSE_SUPPRESS_DAYS`
(default 2). Students whose status is not `scored` are never ranked by score: they are in
`needs_review` without a capacity limit. Scored candidates must have a score at or above
the prediction threshold minus 0.15. The advisor's current assignments scope all
three groups, including follow-ups. A disagreement or an `already_supported` or
`not_needed` deferral for the current prediction run excludes the student from
`not_recently_contacted`; a new run is considered again. Each item and review
item includes `cutoff_day`, `scored_at`, `last_deferral` and `last_assessment`;
the latter two describe the current run or are `null`.

## Action-first data (Addendum 3)

### Reasons and last contact (queue, student detail, priority list)

`GET /predictions`, `GET /predictions/by-student/{student_key}`, the single prediction
`GET /predictions/{m}/{p}/{s}` and every `GET /priority-list` item carry:

```json
{"reasons": ["Chưa nộp bài đánh giá nào đến hết tuần 4", "..."],
 "last_contact": {"at","status","channel","advisor_id","advisor_name"}}
```

- `reasons`: at most 2 plain Vietnamese sentences. Order of choice:
  my due or overdue follow-up; why it cannot be scored; unanswered or planned contact;
  observed facts (nothing submitted while the class median is at least 1; no online activity;
  clicks in the lowest 20% of the class; average submitted score in the lowest 20%); rising trend; for a flagged student with none of these,
  that no specific sign is available; not contacted in the last 7 days.
- The bottom 20% uses average ranks for ties divided by the number of available values; at
  least 10 values are required per fact. A fully tied class has no bottom-20% reason. A separate
  14-day inactivity is reported when `n_clicks_last_14d` is present and equals zero;
  a missing value does not produce that reason.
- `last_contact`: the latest actual attempt by any advisor (`contacted_at`, or the time a
  record was set to `no_response`). `null` means no recorded attempt; a plan is not one.
- `action_data_available` (prediction endpoints only): `false` when these could not be read;
  then do not present empty values as "none".
- Advisor prediction, trajectory and priority-list responses expose `risk_level` (Cao,
  Trung bình, Thấp, or Cần xem xét thủ công) instead of numerical model details.

### Student facts against the class (prediction endpoints)

`"facts": [{"name","label","unit","value","class_median","class_size"}]`

`name` is one of `n_clicks_before_cutoff`, `n_submitted_before_cutoff`,
`avg_score_submitted`, `click_trend_w3_w4`, `n_clicks_last_14d`, taken from the stored `features_json`. The class
is every stored prediction of the same module, presentation and cutoff day (the ML cohort,
which excludes students who withdrew before the cutoff); `class_size` counts those with that
value. A fact the student has no value for is omitted. With fewer than 10 values,
`class_median` and `class_size` are `null`. `GET .../activity` (raw weekly activity) has no
class comparison: it is not computed from stored data.

### Coverage summary and CSV (admin and manager)

`GET /coverage/summary` and `GET /coverage/export.csv` accept optional
`code_module` and `code_presentation`. The CSV contains the same aggregate counts;
exports are audited. Advisors cannot access either endpoint. Neither contains student keys.

The summary returns `generated_at`, `today`, `min_group_size`, `totals`, `by_module`
and `by_advisor`. Counts include `students`, `needing_contact`, `not_yet_contacted`,
`needs_review`, `follow_ups_overdue`, `contacted_last_7d`, `open_cases` and
`closed_by_outcome`. `needing_contact` means scored at or above threshold;
`contacted_last_7d` counts those students with a contact in the last seven days.
Open and overdue counts are intervention counts. Advisor groups follow the current
assignment, including reassigned cases; the case author remains in intervention history.

For managers, counts below 10, including zero, are suppressed, together with related
counts needed to prevent deduction. When an unfiltered total is hidden, its entire
column is hidden in both breakdowns. Every count in a filtered manager response is
hidden: overlapping filters cannot reconstruct a suppressed unfiltered value. This
policy also applies to CSV. Admins receive unsuppressed coverage counts. Suppressed
counts are JSON `null` and empty CSV cells. The manager row `suppressed` flag is true
when its entire row is hidden, including every filtered row.

## BE-12 monitoring and E2 model card (admin)

For admins, a section that cannot be read is
`{"available": false, "reason": "not_configured|file_missing|invalid_file", "message"}`.
Server paths in the source files are never returned.

| Environment variable | File |
|---|---|
| `MONITORING_DRIFT_REPORT` | `drift-report.v1` (`drift_report.json`) |
| `MONITORING_BEHAVIORAL_REPORT` | `eval-report.v1`, subject `behavioral` (`eval_behavioral.json`) |
| `MONITORING_ACTIVE_RELEASE` | `active-model-release.v1` (`active_release.json`) |
| `MONITORING_EVALUATION_REPORT` | `model-evaluation-report.v1` (`model_evaluation_report.json`) |

`GET /monitoring/status`:

- `drift`: `available, run_id, created_at, decision, recommended_action, max_psi,
  max_psi_feature, psi_by_feature, slice_shift_pattern, ground_truth_available,
  semantic_anomaly_detected, schema_valid, current_row_count, baseline_row_count`
  Added for the drift runbook, all read from `drift-report.v1` and never computed from
  guesses: `volume_ratio`, `semantic_anomalies` (list), `schema_errors` (list),
  `triage_state` (same value as `decision`: `NO_DRIFT | WARN_MONITOR |
  DRIFT_RETRAIN_RECOMMENDED | DATA_QUALITY_OR_SEMANTIC_FAILURE`),
  `drifted_features` (`[{feature, psi, ks_stat, ks_pvalue}]`, PSI above 0.10, worst first),
  `slice_drift` (`{pattern, by_module: [{code_module, psi}]}`), `not_measured_label`
  (`"chưa đo"`) and `not_measured` (names among `drifted_features, slice_drift,
  volume_ratio, semantic_anomalies` the report did not contain). An unmeasured part is
  `null`, never 0 or `[]`.
- `behavioral_gate`: `available, run_id, created_at, status (pass|warn|fail|skipped),
  summary {total, pass, warn, fail, skipped}, checks [{id, name, status, threshold,
  observed, details}]`
- `active_release`: `available, updated_at, release_id, model_version, snapshot_version,
  production_threshold, promoted_at, previous_release_id`

`GET /model-card` -> `{"active_release": <as above>, "evaluation": ..,
"evaluation_matches_release": true|false|null}`. `evaluation` is `available, run_id,
generated_at, split, model_version, model_type, snapshot_version, sample_count,
positive_count, metrics, calibration_bins, workload_curve, fairness, gate`; field meanings are
in the ML repository's `docs/EVALUATION_REPORT.md`.

`GET /system/info` (any logged-in role) -> `{"model_version", "model_name",
"data_snapshot_date", "trained_at", "last_scored_at"}`. Identifiers and dates only: no
scores, thresholds or student data. `model_version` comes from the active release (else the
evaluation report), `model_name` is the evaluation report's `model_type`,
`data_snapshot_date` is set only when the snapshot version itself is a date
(`YYYY-MM-DD`, `YYYYMMDD`, optionally followed by `T`/`_`/`-` text), `trained_at` is the
active release's `trained_at` when the file has one, `last_scored_at` is
`max(ml_predictions.scored_at)`. Anything unknown is `null` (the UI shows "chưa đo").

`GET /monitoring/llm-health` (admin) -> over the last 7 days of `llm_calls` and `briefs`:
`{"enabled": true, "window_days": 7, "min_count": 10, "calls", "ok_rate", "api_error_rate",
"validation_failed_rate", "latency_ms_p50", "latency_ms_p95", "briefs", "fallback_rate",
"not_measured_label": "chưa đo"}`. `fallback_rate` is the share of briefs created in the
window whose `content.generation_status` is `fallback_review` (`llm_calls` has no fallback
column). Rates are over `calls`, except `fallback_rate`, which is over `briefs`. A count
below 10 is `null`, and so is every rate or percentile based on it. If the database or
table cannot be read: `{"enabled": false, "reason": "database_not_configured|table_unavailable",
"message"}`.

### Monitoring alerts (MON-02)

`GET /monitoring/alerts` (admin only; no token 401, advisor/manager 403) ->
`{"generated_at", "alerts": [...], "counts": {"total", "critical", "warn", "info"}}`. Each alert is
`{"code", "severity": "info|warn|critical", "title" (Vietnamese), "detail", "metric", "value",
"threshold", "since"}`, ordered critical, warn, info. `since` is when the alert reached its current
severity: the source report's `created_at`/`generated_at` when it has one, else the time of the
first evaluation that saw it (without a database: the current evaluation). Values are aggregates
only; no student data and no server paths. `GET /monitoring/status` keeps its fields and adds
`"alerts": {"counts", "top": [3 x {"code", "severity", "title"}]}`.

| Code | Severity | Rule (default, setting) |
|---|---|---|
| `drift_decision` | warn / critical | drift triage not `no_drift`; `FAIL`/`RETRAIN`/`CRITICAL`/`BLOCK` in the state is critical, anything else warn |
| `drift_psi` | warn / critical | max PSI (feature PSI or `max_psi`) > 0.10 warn, > 0.20 critical, the platform drift monitor's fail line (`MONITORING_PSI_WARN`, `MONITORING_PSI_CRITICAL`) |
| `drift_volume_ratio` | warn | volume ratio outside 0.5-2.0 (`MONITORING_VOLUME_RATIO_LOW/HIGH`) |
| `fairness_fnr_gap` | critical | evaluation report `fairness.max_fnr_gap` > 0.10 (`MONITORING_FNR_GAP_LIMIT`); `null` (too few comparable groups, ML small-sample guard) raises nothing |
| `model_gate` | warn / critical | evaluation report `gate` is warn / fail |
| `behavioral_gate` | warn / critical | behavioral gate overall status warn / fail |
| `evaluation_scorecard` | warn / critical | newest run under `EVALUATIONS_DIR` has warn / fail checks |
| `llm_api_error_rate` | warn | > 5% (`MONITORING_LLM_API_ERROR_WARN`) |
| `llm_validation_failed_rate` | warn | > 5% (`MONITORING_LLM_VALIDATION_FAILED_WARN`) |
| `llm_fallback_rate` | warn | > 20% (`MONITORING_LLM_FALLBACK_WARN`) |
| `report_stale_drift`, `report_stale_behavioral` | warn | report file older than 36 h (`MONITORING_STALE_HOURS`) |
| `*_missing` | info | input absent or unreadable: "Chưa có báo cáo ..."; never an error |

Comparisons are strict (equal to the limit does not alert). LLM rates come from
`/monitoring/llm-health`, so under 10 calls/briefs they are `null` and raise nothing. Release
and evaluation files are per-release artifacts and are not checked for staleness.

State changes are written to `audit_logs` (`action` `monitoring.alert`, `entity`
`monitoring_alert`, `entity_id` = alert code, `user_id` null, payload `severity`,
`previous_severity`, `metric`, `value`, `threshold`, `since`; no email or other person data). An entry is
written when a code first appears, changes severity, or goes away (`severity` `ok`). The last
entry per code is the state, so repeated calls write nothing; no new table or migration. Writes are
serialised within one process only: several API processes can each record the same change once.
Alerts are evaluated on every `GET /monitoring/alerts` and `GET /monitoring/status`, and by a
background task started in the app lifespan every `MONITORING_ALERT_INTERVAL_SECONDS` (default
900, `0` turns it off; only with a database). It starts after the OULAD warm-up task is created
and is cancelled at shutdown.

## Rescore worker contract

`contracts/rescore-output.v1.schema.json` and `rescore-output.v1.example.json` are identical
copies of the ML repository's files. Change both repositories together.

## Deployment notes

Run `alembic upgrade head` (revisions `6d7e8f901234` (support tracking), `6f7a8b9c0d1e`,
`7e8f90123456`, `8f9012345678`,
`9a0123456789`, `ab1234567890` and `bc2345678901`). Downgrading
`9a0123456789` deletes the feedback-loop data; downgrading `bc2345678901`
deletes saved weekly capacities.

| Table | `lg_api` | `lg_ml_writer` |
|---|---|---|
| `advisor_assignments` | SELECT, INSERT, UPDATE, DELETE | - |
| `advisor_capacity` | SELECT, INSERT, UPDATE | - |
| `interventions` | SELECT, INSERT, UPDATE | - |
| `prediction_assessments` | SELECT, INSERT | - |
| `ml_risk_trajectory` | SELECT | SELECT, INSERT, UPDATE, DELETE |
| `student_deferrals` | SELECT, INSERT | - |
| `manual_flags` | SELECT, INSERT | - |
| `student_outcomes` | SELECT, INSERT, UPDATE | - |

`lg_api` also needs USAGE and SELECT on `interventions_intervention_id_seq`,
`prediction_assessments_assessment_id_seq`, `student_deferrals_deferral_id_seq` and
`manual_flags_flag_id_seq`. Default privileges apply only when the migration
runs as the role that defined them, and may give `lg_api` write access to
`ml_risk_trajectory`; revoke it explicitly.

## Authorization and privacy audit

An advisor's request for a student outside their assignments returns the same
`403 FORBIDDEN` as a request for a missing student. This applies to direct profile URLs,
by-student lookups, brief IDs and copilot session IDs. A by-student result includes only
the matching assigned profiles. Copilot sessions also require the caller to own the
session. Updating an intervention requires both student assignment and authorship for
advisors. Admin retains the existing authorship rules for their own follow-ups and
copilot sessions.

Every successful single-profile detail read writes a `prediction_detail` audit row with
the caller's user ID, the profile's pseudonymous key, module, presentation and timestamp.
The by-student lookup and activity endpoints also record their own read events.
Protected API authorization denials record the actor, HTTP method and route template in
`authorization_denied` audit rows.

### Seed and upgrade

`db_seed_full.sql` loads predictions without assignments. Develop and demo as admin, or
assign the demo profiles to the intended advisor account through `PUT /assignments`
before opening the advisor queue. The account seed command provisions accounts separately
from student assignments.

Apply the role-constraint migration before provisioning manager accounts. Downgrading
requires resolving manager accounts first. PostgreSQL rejects the downgrade
transactionally while any account has the manager role.

## Endpoint access matrix

| Method and path | Advisor | Manager | Admin |
|---|---|---|---|
| `GET /openapi.json` | Public | Public | Public |
| `HEAD /openapi.json` | 403 | 403 | Allow |
| `GET /docs` | Public | Public | Public |
| `HEAD /docs` | 403 | 403 | Allow |
| `GET /docs/oauth2-redirect` | 403 | 403 | Allow |
| `HEAD /docs/oauth2-redirect` | 403 | 403 | Allow |
| `GET /redoc` | Public | Public | Public |
| `HEAD /redoc` | 403 | 403 | Allow |
| `GET /assignments/advisors` | 403 | 403 | Allow |
| `PUT /assignments` | 403 | 403 | Allow |
| `POST /assignments/remove` | 403 | 403 | Allow |
| `GET /assignments` | Assigned only | 403 | Allow |
| `GET /me/capacity` | Own | 403 | Own |
| `PUT /me/capacity` | Own | 403 | Own |
| `POST /predictions/{code_module}/{code_presentation}/{student_key}/interventions` | Assigned only | 403 | Allow |
| `GET /predictions/{code_module}/{code_presentation}/{student_key}/interventions` | Assigned only | 403 | Allow |
| `PUT /predictions/{code_module}/{code_presentation}/{student_key}/interventions/{intervention_id}` | Assigned only | 403 | Allow |
| `GET /follow-ups` | Assigned only | 403 | Own records |
| `GET /predictions/export.csv` | Assigned only | 403 | Allow |
| `POST /predictions/{code_module}/{code_presentation}/{student_key}/assessments` | Assigned only | 403 | Allow |
| `GET /predictions/{code_module}/{code_presentation}/{student_key}/assessments` | Assigned only | 403 | Allow |
| `GET /assessments/export.csv` | 403 | 403 | Allow |
| `POST /predictions/{code_module}/{code_presentation}/{student_key}/deferrals` | Assigned only | 403 | Allow |
| `GET /predictions/{code_module}/{code_presentation}/{student_key}/deferrals` | Assigned only | 403 | Allow |
| `POST /predictions/{code_module}/{code_presentation}/{student_key}/manual-flags` | Assigned only | 403 | Allow |
| `GET /predictions/{code_module}/{code_presentation}/{student_key}/manual-flags` | Assigned only | 403 | Allow |
| `POST /outcomes/replay` | 403 | 403 | Allow |
| `GET /observations/summary` | 403 | Module counts, groups of 10 or more | Allow |
| `GET /feedback/ml-export` | 403 | 403 | Allow |
| `GET /feedback/summary` | 403 | 403 | Allow |
| `GET /feedback/export.csv` | 403 | 403 | Allow |
| `GET /coverage/summary` | 403 | Numeric totals | Allow |
| `GET /predictions/{code_module}/{code_presentation}/{student_key}/trajectory` | Assigned only | 403 | Allow |
| `GET /priority-list` | Assigned only | 403 | Allow |
| `GET /monitoring/status` | 403 | 403 | Allow |
| `GET /model-card` | 403 | 403 | Allow |
| `GET /monitoring/llm-health` | 403 | 403 | Allow |
| `GET /monitoring/alerts` | 403 | 403 | Allow |
| `GET /admin/stream` | 403 | 403 | Allow |
| `POST /admin/stream/commands` | 403 | 403 | Allow |
| `GET /system/info` | Allow | Allow | Allow |
| `POST /auth/login` | Public | Public | Public |
| `GET /auth/me` | Allow | Allow | Allow |
| `GET /metrics` | Internal scraper | Internal scraper | Internal scraper |
| `GET /health` | Public | Public | Public |
| `GET /evaluations` | 403 | 403 | Allow |
| `POST /evaluations/run` | 403 | 403 | Allow |
| `GET /evaluations/run-status` | 403 | 403 | Allow |
| `GET /evaluations/{run_id}` | 403 | 403 | Allow |
| `GET /predictions` | Assigned only | 403 | Allow |
| `GET /predictions/{code_module}/{code_presentation}/{student_key}/brief` | Assigned only | 403 | Allow |
| `GET /predictions/stats` | Assigned only | 403 | Allow |
| `GET /predictions/{code_module}/{code_presentation}/{student_key}` | Assigned only | 403 | Allow |
| `POST /predictions/{code_module}/{code_presentation}/{student_key}/rescore` | 403 | 403 | Allow |
| `POST /predictions/{code_module}/{code_presentation}/{student_key}/rescore/{request_id}/confirm` | 403 | 403 | Allow |
| `GET /predictions/{code_module}/{code_presentation}/{student_key}/rescores` | 403 | 403 | Allow |
| `GET /predictions/{code_module}/{code_presentation}/{student_key}/activity` | Assigned only | 403 | Allow |
| `GET /predictions/{code_module}/{code_presentation}/{student_key}/support` | Assigned only | 403 | Allow |
| `POST /predictions/{code_module}/{code_presentation}/{student_key}/support` | Assigned only | 403 | Allow |
| `GET /predictions/{code_module}/{code_presentation}/{student_key}/history` | Assigned only | 403 | Allow |
| `GET /predictions/{code_module}/{code_presentation}/class-statistics` | Assigned class | 403 | Allow |
| `GET /admin/statistics` | 403 | 403 | Allow |
| `GET /predictions/by-student/{student_key}` | Assigned only | 403 | Allow |
| `POST /briefs/generate` | Assigned only | 403 | Allow |
| `GET /briefs/{brief_id}` | Assigned only | 403 | Allow |
| `PUT /briefs/{brief_id}` | Assigned only | 403 | Allow |
| `POST /briefs/{brief_id}/decision` | Assigned only | 403 | Allow |
| `GET /briefs/chat/quick-prompts` | Allow | 403 | Allow |
| `POST /briefs/chat/sessions` | Assigned only | 403 | Allow |
| `GET /briefs/chat/sessions/{session_id}` | Assigned only | 403 | Own records |
| `GET /briefs/chat/sessions/{session_id}/messages` | Assigned only | 403 | Own records |
| `POST /briefs/chat/sessions/{session_id}/messages` | Assigned only | 403 | Own records |
| `POST /briefs/chat/sessions/{session_id}/finalize-brief` | Assigned only | 403 | Own records |
| `GET /audit-logs` | 403 | 403 | Allow |
