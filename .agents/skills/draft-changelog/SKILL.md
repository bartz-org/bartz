---
name: draft-changelog
description: Instructions on how to draft the changelog before release.
---

We keep the changelog in `docs/changelog.md`. It stays empty during development, and we add a changelog entry as part of the release workflow (the workflow is in `make help`). The changelog entries are not detailed, they are high-level overviews. However, the first step in producing a new entry is preparing a detailed draft. You (Claude) prepare the draft, while I (the human) turn the draft into the final overview.

Please write the new entry draft in the changelog. Guidelines:
- nested list with `- ` as bullet
    - each list item short, max 100 characters, better 50
    - nest and add items instead of trying to explain details in one big item
    - actually structure items hierarchically and logically, don't abuse items as sentences
        - you have to actually structure what you want to say as items
        - this is not prose
        - I am repeating this because without guidance your nested lists look like someone wrote dense prose and then minimally post-processed it by splitting it up with bullets
        - For example, the family of this item is violating the rules.
- sources, high to low-level:
    - PRs
        - my PR titles and descriptions are gnomic and unreliable, sorry about that
    - commit titles
    - commit message bodies
    - actual diff(s)

The last release is identified by the most recent version tag on branch `main`.
