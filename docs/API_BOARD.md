# Advisor work board API

Design: `ba-srs/06-work-queue-design.md`. All dates are board days: the real local date
(UTC+7) or, with the demo clock on, the real date plus the clock offset. Model scores
never appear in any board response.

## Endpoints

| Method and path | Who | Purpose |
|---|---|---|
| `GET /me/board` | advisor | Recompute this advisor's items when the board day or roster changed, then return the board |
| `PATCH /me/board/items/{id}` | advisor | Move, reorder, pin, snooze or dismiss one item |
| `POST /me/board/items` | advisor | Add a person by hand (`201`; `409 OPEN_ITEM_EXISTS` when an open item exists) |
| `POST /me/board/bulk` | advisor | Move, snooze or dismiss up to 100 items, all or nothing |
| `GET /me/board/export.csv` | advisor | Today and week columns (UTF-8 with BOM) |
| `GET /admin/demo-clock` | admin | `{enabled, today, course_day}` |
| `POST /admin/demo-clock/advance` | admin | `{days: 1..7}`; `404 DEMO_CLOCK_DISABLED` unless `DEMO_CLOCK=1` |
| `GET /manager/board-metrics` | manager, admin | Aggregates; any count below 10 is `null` |

`GET /me/board` returns `{today, demo_clock, course_day, columns:{today,week,backlog,snoozed,done}, totals}`.
Each item is `{id, person_key, column, priority, source, reasons:[{code,label}], pinned, position,
snoozed_until, dismiss_reason, done_kind, labels, age_days, note, modules:[{code_module,
code_presentation, student_key, level, flagged}]}`. `done` shows the last 14 days.

PATCH body (all optional, at least one): `column` (`today|week|backlog|snoozed|done`), `position`
(0-based index in the target column), `pinned`, `snoozed_until`, `dismiss_reason`
(`already_contacted|not_enrolled|not_a_concern|other`), `dismiss_note` (required for `other`).
Dismiss cannot be combined with other fields. `column: done` closes the item. A snooze date must be
after today and at most 365 days ahead (`422 SNOOZE_DATE_INVALID`). A finished item answers `409 ITEM_DONE`.
Pinning puts the item first in `today`.

Reasons: `idle14_missed`, `low_score`, `follow_up_due`, `idle14`, `missed_deadline`, `model_flag`, `manual`.
Labels: `worsened`, `recovered`, `stale` (Vietnamese text is in `reasons[].label`).

Errors: an item that is missing, someone else's, or of a person no longer assigned all answer
`403 FORBIDDEN`. Validation errors are `422`.

## Rules

Signals use only OULAD rows up to the course day (27 plus the clock offset):

- idle14: no click in the last 14 days, or never.
- missed_deadline: a non-exam assessment due on or before the course day has no submission by then.
- low_score: an assessment submitted in the last 7 days scored below 40.
- model_flag: a module is scored at or near the threshold (`flagged`).
- follow_up_due: the person's earliest open follow-up date has arrived.

Priority: P1 when (idle14 and missed_deadline), low_score, or follow_up_due; P2 for idle14, missed_deadline or
model_flag alone; no item otherwise.

Placement, on each board day or roster change (done under a per-advisor lock):

1. New system items start in `week`. A person has at most one open item.
2. Untouched P1 items fill `today` up to 8 system items (advisor-added items do not count);
   ranking: P1 before P2, new first, more affected modules, model flag, longest waiting.
3. Untouched items still in `week` after 7 days move to `backlog`.
4. Snoozed items return on their date: P1 to `today`, others to `week`.
5. Items an advisor touched are never moved or removed by the system. If the person worsens the item
   gets the `worsened` label, if the signals clear it gets `recovered`. Untouched items that clear close as
   `done_kind: recovered`.
6. `stale` is shown when an open item is 14 days old or more.
7. A dismissed person stays off the board 14 days, a contacted person 7 days, unless a follow-up is due.
8. When a person is reassigned the open item moves to the new advisor; when the assignment is removed it closes.

### Weekly re-scoring (BE-20)

A prediction with `cutoff_day > 27` comes from the weekly stream. Baseline data behaves as above.
An alert (near or above the threshold, from `ml_risk_trajectory` since `cutoff_day` 27) is then an open
case until handled; a lower score never closes it. Board items and `GET /priority-list` rows carry the
optional `alert_state` and `weeks_open` (no score or threshold):

- `escalated`: level above last week's, or above the level when it was handled (this reopens it);
- `new`: first alert this week;
- `carried`: open from earlier weeks (`weeks_open` weeks);
- `below_threshold`: open, currently under the near-threshold band.

A reopened case stays open in later weeks, even when the level drops again, until it is handled again.
Handled means a `contacted` or `closed` intervention (`planned` and `no_response` keep the case open), a disagreement not followed by a later "agree", or an
`already_supported` / `not_needed` deferral. These and manual flags hold across weekly runs; due follow-ups
return as before. Within one priority the order is the list above, then higher level, then longer open.
A weekly run or a new decision refreshes the board on the same day. Coverage `needing_contact` also counts
open cases that once reached the threshold.

Saving a status update on the intervention endpoints moves the person's open item: `closed` goes to done
(`closed`), `contacted` goes to done (`contacted`), a future follow-up date snoozes the item until that date.

## Manager metrics

`{new_7d, handled_7d, open_backlog, median_days_to_first_contact, dismissed_by_reason}` over the last 7 days.
Handled means contacted or closed. Counts below 10 are `null` (also each reason, and the median needs at least 10
contacted items). Nothing is per advisor.

## Demo clock

`DEMO_CLOCK=1` lets an admin advance the board day (single row table `demo_clock`) so old OULAD data can be
replayed: course day 27 plus the offset. Without it the real date is used and advance answers 404.

## Data

Tables `work_item` (one open item per person: partial unique index on `person_key` where `done_kind IS NULL`),
`work_item_event` (every change, `actor_id` null for the system), `work_board_state` and `demo_clock`.
Migration `ef5678901234` works on SQLite and PostgreSQL and mirrors the table grants of `advisor_assignments`
to the application role. Signals are read from `OULAD_DATA_DIR` (`studentInfo.csv`, `studentVle.csv`,
`assessments.csv`, `studentAssessment.csv`) once per presentation and cached; there are no per-person queries.
Without the dataset the board works from model flags and follow-ups only.
The `CURRENT_PRESENTATION` environment variable selects the active serving term;
its default is `2014B`. `GET /system/info` exposes it as `current_presentation`.

