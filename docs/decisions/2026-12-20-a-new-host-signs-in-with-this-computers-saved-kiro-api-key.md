# A new host signs in with this computer's saved Kiro API key

Decided by: Bolin Chen (maintainer, @bolichen97)
Date: 2026-12-20

## Decision
A cloud launch, the owner's own (`POST /api/cloud/launch`) or an app's (`ctx.hosts.launch`),
may choose `sign_in: "api_key"`: the new host is signed in with the `KIRO_API_KEY` this
computer saved in its data home's `.env`, with no device code and no person in the loop. The
key is read by the gateway's launch worker only, never passes through a chat, an app or an
answer, and reaches the host sealed to a key pair the host made, so AWS never stores it.
Without a saved key the launch is refused `no_saved_key`. The device-code and skip choices
stay as they are, and an app launch still skips the sign-in unless it asks.

## Why
Starting a new machine for pods or a test should not need a key typed in again or a person
running a Kiro sign-in by hand. In the maintainer's words: "这样我们启动新的Pod之类的话，就不需要再配置API
key，或者让用户手动去做kiro-cli登录" (so that when we start a new pod or the like, we no
longer need to configure the API key again, or have the user do the kiro-cli login by hand).

## Evidence
Placeholder: the maintainer restates this decision on the pull request that adds this
entry, and this line then links that comment. Implementation: `cloud/launch_api_key.py`,
`cloud/api_key_handoff.py`, `cloud/api_key_seal.py`, `cli_kas_api_key.py`,
`dashboard/handlers/kas_api_key_save.py`.
