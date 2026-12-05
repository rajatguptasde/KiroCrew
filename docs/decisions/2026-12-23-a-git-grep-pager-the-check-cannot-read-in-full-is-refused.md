# A git grep pager the check cannot read in full is refused

Decided by: Bolin Chen (maintainer, @bolichen97)
Date: 2026-12-23

## Decision

While the self-protection rule that stops an agent killing Kiro Crew is on, a `git grep`
whose pager the check cannot read in full within its existing bounds (the 20 KiB
substitution budget and the size of the command) is refused, unless the part it did read
already found a kill, with a refusal of its own that names the unread pager, says how to
write the command so it passes (write long variable values out, name the pager directly
rather than through another `git grep`'s pager, or run each `git grep` as a command of its
own), and that no session override waives.

## Why

- The issue asks the check to fail closed where it cannot read a value. Past those bounds
  the unread part was treated as absent, so a pager that stops Kiro Crew was allowed.
- No bounded read reaches past them exactly; refusing there was the only option that closes
  the issue's forms. Its cost was put to the maintainer with the options: a few very long or
  deeply nested ordinary `git grep` commands are refused too, only while that rule is on.
- For this one case it replaces the 2026-11-24 ruling on #34166 that there is "no refusal
  because a value could not be read". The 2026-11-28 entry on the substitution budget is
  unchanged: this refusal has its own key and wording.

## Evidence

- https://github.com/kirodotdev/KiroCrew/pull/52173#issuecomment-7972925690 -- the
  maintainer's decision, restated for the record. An AI agent posted it from the
  maintainer's account on the maintainer's instruction; the maintainer did not type it.
- https://github.com/kirodotdev/KiroCrew/pull/34166#issuecomment-7131301351 -- the
  2026-11-24 ruling it replaces for this case.
- https://github.com/kirodotdev/KiroCrew/issues/34098 -- the issue.
