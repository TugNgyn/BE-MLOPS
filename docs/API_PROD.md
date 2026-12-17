# Production advisor API (PROD-01b)

## POST /briefs/chat/sessions/{session_id}/suggest-update

The assigned advisor who owns the chat session can submit `advisor_note` (1–2000
characters) to suggest fields for the status form. The response contains `fields`
and `source` (`llm` or `rules`). Optional fields are `channel`, `status`,
`needs_support`, `barrier`, `support_given`, `follow_up_date`, and `note`.
`barrier` corresponds to `main_barrier` in the intervention request; enum values
are those accepted by that request. Unrecognized values are omitted. The rules
fallback recognizes a limited set of explicit Vietnamese phrases. Suggestions
require advisor review; this call does not save the note or an intervention.
Invalid input returns 422; prompt-injection attempts return 400; unauthorized
access returns 403.

Advisor work is organised per person: one person has one advisor for all of their
modules. A person is identified by `person_key`, computed by the backend from
`studentInfo.csv` as `sha256("learnguard:person.v1:{id_student}")[:16]`. The raw
student id is never stored or returned.

Advisors never see model scores (`risk_score`, `threshold`, `model_version`,
`run_id`). Modules carry only the level labels used by the work list.

## Level values

Module `level` and person `level` use the existing work-list labels:

| Level | Meaning |
|---|---|
| `Cao` | scored, at or above threshold |
| `Trung bình` | scored, near threshold (within 0.15 below it) |
| `Cần xem xét thủ công` | not scored; needs manual review |
| `Thấp` | scored, below the near-threshold band |

A person's `level` is the worst of their module levels, in the order above.
`flagged` on a module is true when it is scored and at or near threshold.
`flagged_modules` is the number of flagged modules and `total_modules` the number
of modules. The frontend shows this as `flagged_modules/total_modules`.

## GET /me/students

Lists the calling advisor's people, one row each. Scope is the advisor's own
assignments only.

Query parameters:

- `search` (optional, max 64 chars): case-insensitive; matches `person_key`, a `student_key` or a module code.
- `code_module` (optional): people with at least one module in this code.
- `status` (optional): `not_contacted`, `planned`, `contacted`, `no_response`, `closed`.
- `level` (optional): the person's `level`; `Cao`, `Trung bình`, `Thấp`, `Cần xem xét thủ công`.
- `page` (default 1, min 1), `page_size` (default 50, 1..100).

Response:

```json
{
  "summary": {"total": 2, "needs_attention": 1, "not_contacted": 2, "due_follow_up": 0},
  "total": 2,
  "page": 1,
  "page_size": 50,
  "items": [
    {
      "person_key": "aaaaaaaaaaaaaaaa",
      "modules": [
        {"code_module": "BBB", "code_presentation": "2014B", "student_key": "...", "level": "Cao", "flagged": true}
      ],
      "level": "Cao",
      "flagged_modules": 1,
      "total_modules": 2,
      "last_contact": null,
      "follow_up_date": null,
      "status": "not_contacted"
    }
  ]
}
```

- `summary` counts all of the advisor's people, ignoring filters and paging.
- `needs_attention`: people with at least one flagged module.
- `due_follow_up`: people whose earliest open follow-up is today or earlier.
- `status`: the latest intervention on any of the person's modules, or `not_contacted`
  when there is none.
- `last_contact`: latest `contacted_at` across the person's interventions.
- `follow_up_date`: earliest follow-up date of an unclosed intervention.
- Order: worst `level` first, then more `flagged_modules`, then `person_key`.

Errors: 422 for an invalid `status`, `level`, `page_size` or `page`. 403 for the manager role.
An admin has no assignments, so gets an empty list.

## GET /me/students/{person_key}

Returns the same person object as one item of the list above.

- 200 when the calling advisor is assigned at least one module of the person.
- 403 otherwise, including for unknown keys (the response does not reveal which).

## Weekly work list: GET /priority-list

One item per person (PROD-01b). Existing module fields stay; these fields are added:

- `person_key`: the person, or `null` when the student has no person mapping
  (such a student is returned as a single-module row).
- `modules`: every module of the person, with `level` and `flagged`.
- `level`, `flagged_modules`, `total_modules`: as above.

Row fields (`code_module`, `code_presentation`, `student_key`, `risk_level`,
`reasons`, `last_contact`, ...) describe the worst actionable module of the person.
`category` is `follow_up_due` when any of the person's modules has a due follow-up,
otherwise `not_recently_contacted`. `follow_up_date` is the earliest due date.
`rank` is the position in the list.

`needs_review` remains per module.

`GET /priority-list/export.csv` exports the same ordered, scoped work-list items.
It accepts the same filters and an optional `limit` (1–50000) for the first N
rows; without `limit` it exports all rows, up to the 50000-row export cap. The
`Mã sinh viên` column contains `person_key` (missing mappings are rendered as
missing data). The endpoint has the same access policy as the work list.

## Person key on other responses

- `GET /follow-ups`: each item has `person_key` (null when unmapped).
- `GET /assignments`: each item has `person_key` (null when unmapped).

## Admin: assignment settings

- `GET /admin/assignment-settings` returns `{max_students_per_advisor, unassigned_count}`.
- `PUT /admin/assignment-settings` takes `{max_students_per_advisor}`, with a value from 1 to 1000.
  Admin only.

## Limits

- Students without a row in `student_person` are not in `/me/students`.
- Audit entries record counts and flags only, never the search text.
