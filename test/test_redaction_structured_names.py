"""Labelled values after a listed credential name, the command-line and ``.netrc``
readers, and private keys masked body only (synthetic values only)."""

from __future__ import annotations

import base64
import json

import pytest
from named_cases_helpers import named_cases
from redaction_structured_cases import (
    HEX,
    PEM_BEGIN,
    PEM_BODY,
    PEM_END,
    assert_linear_work,
)

from kiro_crew.security.redaction_structured import (
    TAG,
    StreamRedactor,
    TableError,
    build_table,
    redact,
)
from kiro_crew.security.redaction_structured.model import TEXT_AFTER_TAG
from kiro_crew.security.redaction_structured.table import ROWS, TABLE
from kiro_crew.testing.synthetic_credentials import (
    ALNUM,
    aws_secret,
    github_classic,
    synth,
)

LABELLED = next(r for r in TABLE.known_keys if r.id == "labelled.secret")


def _secret_rules(text: str) -> list[str]:
    return [rule for _, _, rule, tier in redact(text)[1] if tier == "secret"]


# ── The listed names ──

#: Common credential names the ``labelled.secret`` row lists, each read in four spellings.
_LISTED = """PASSWORD DB_PASSWORD DATABASE_PASSWORD POSTGRES_PASSWORD MYSQL_PASSWORD REDIS_PASSWORD
ADMIN_PASSWORD SMTP_PASSWORD MYSQL_PWD PASSWD SECRET SECRET_KEY CLIENT_SECRET APP_SECRET
JWT_SECRET API_SECRET API_KEY OPENAI_API_KEY ANTHROPIC_API_KEY ACCESS_TOKEN REFRESH_TOKEN
AUTH_TOKEN GITHUB_TOKEN GH_TOKEN NPM_TOKEN SLACK_BOT_TOKEN SENTRY_AUTH_TOKEN TWILIO_AUTH_TOKEN
PGPASSWORD AUTHORIZATION_TOKEN TOKEN""".split()
#: Known gaps: credential names the row does not list. An opaque value after one stays
#: visible; a value of a published format is still masked by its format row.
_UNLISTED = """EMAIL_PASSWORD LDAP_PASSWORD RABBITMQ_PASSWORD KEYSTORE_PASSWORD DB_PASS SMTP_PASS
SESSION_SECRET COOKIE_SECRET WEBHOOK_SECRET SIGNING_SECRET SENDGRID_API_KEY STRIPE_SECRET_KEY
ACCESS_KEY STORAGE_ACCESS_KEY PRIVATE_KEY API_TOKEN BEARER_TOKEN GITLAB_TOKEN DB_CREDENTIALS
BASIC_AUTH""".split()


def test_the_row_lists_the_names_these_tests_read() -> None:
    keys = {k.replace(".", "").replace("_", "").lower() for k in LABELLED.keys}
    assert {n.replace("_", "").lower() for n in _LISTED} <= keys
    assert not {n.replace("_", "").lower() for n in _UNLISTED} & keys


def _spellings(name: str) -> list[str]:
    words = name.lower().split("_")
    camel = words[0] + "".join(w.title() for w in words[1:])
    return [name, name.lower(), camel, "-".join(words)]


@pytest.mark.parametrize("name", _LISTED)
def test_an_opaque_value_after_a_listed_name_is_masked_in_every_spelling(name: str) -> None:
    value = synth(32, ALNUM, 70)
    for spelling in _spellings(name):
        for text in (
            f"{spelling}={value}\n",
            f"  {spelling}: {value}\n",
            f'{{"{spelling}": "{value}"}}',
        ):
            assert redact(text)[0] == text.replace(value, TAG), text
    flag = "--" + "-".join(name.lower().split("_"))
    assert redact(f"tool {flag} {value} x")[0] == f"tool {flag} {TAG} x"


@pytest.mark.parametrize("name", _UNLISTED)
def test_stays_visible_known_gap_an_opaque_value_after_an_unlisted_name(name: str) -> None:
    value = synth(32, ALNUM, 70)
    for spelling in _spellings(name):
        for text in (
            f"{spelling}={value}\n",
            f"  {spelling}: {value}\n",
            f'{{"{spelling}": "{value}"}}',
        ):
            assert redact(text)[0] == text, text
    flag = "--" + "-".join(name.lower().split("_"))
    assert redact(f"tool {flag} {value} x")[0] == f"tool {flag} {value} x"


@pytest.mark.parametrize(
    "key",
    ["author", "AUTHOR_NAME", "NextToken", "nextPageToken", "csrf_token", "PASSWORD_FILE"],
)
def test_a_name_that_is_no_credential_name_stays(key: str) -> None:
    text = f"{key}={synth(32, ALNUM, 69)}\n"
    assert redact(text)[0] == text


def test_stays_visible_known_gap_a_name_that_only_holds_the_aws_words() -> None:
    """``MyAppSecretAccessKey`` is neither the AWS label nor a listed name."""
    text = f"MyAppSecretAccessKey={aws_secret()}"
    assert redact(text)[0] == text


def test_the_aws_names_keep_their_own_value_gate() -> None:
    # Owner decision O1b: the AWS label rows read the AWS value shapes only, so another
    # value after an exact AWS name stays.
    value = synth(32, ALNUM, 71)
    for text in (f"AWS_SECRET_ACCESS_KEY={value}", f'{{"SessionToken": "{value}"}}'):
        assert redact(text)[0] == text


def test_a_listed_credential_name_beats_the_git_row() -> None:
    # Owner ruling R4: a label is the evidence; the object-name row is only an alphabet
    # and a length. A webhook or JWT secret is often 40 or 64 hex characters.
    sha = synth(40, HEX, 72)
    assert redact(f"JWT_SECRET={sha}\n")[0] == f"JWT_SECRET={TAG}\n"


def test_a_yaml_value_and_a_code_name() -> None:
    assert redact("  password: hunter2hunter2\n")[0] == f"  password: {TAG}\n"
    assert redact("db_password = abc123XYZ789\n")[0] == f"db_password = {TAG}\n"
    for text in (
        "    password: SecretStr\n",
        "    token: Optional[str] = None\n",
        "password = user_password\n",
    ):
        assert redact(text)[0] == text


@pytest.mark.parametrize(
    "lead", ["q ", "line\nq ", "'", '"', "[", "{", "x,", "q export ", "WARNING:root:"]
)
def test_an_assignment_after_a_word_or_an_opener_is_masked(lead: str) -> None:
    # The same pair the line-start reader masks, later on a line.
    value = "FAKEfake0000TESTtest1111"
    assert redact(f"{lead}password={value}")[0] == f"{lead}password={TAG}"
    if lead.endswith(" "):
        assert redact(f"{lead}secret = {value}")[0] == f"{lead}secret = {TAG}"
    # A bare name with no digit still reads as a code variable there.
    for text in (f"{lead}password=user_password", f"{lead}password=pw"):
        assert redact(text)[0] == text


@pytest.mark.parametrize(
    ("lead", "close"), [("{", "}"), ("[", "]"), ("{u=b, ", "}"), ("request failed (", ") at 3")]
)
def test_an_assignment_inside_closed_brackets_is_masked(lead: str, close: str) -> None:
    value = "FAKEfake0000TESTtest1111"
    assert redact(f"{lead}password={value}{close}")[0] == f"{lead}password={TAG}{close}"
    # A call or an index there is still code.
    for text in (f"{lead}password=getpass(){close}", f"{lead}password=x[0]{close}"):
        assert redact(text)[0] == text


def test_after_a_colon_only_an_unquoted_value_is_read_up_to_a_colon() -> None:
    value = "FAKEfake0000TESTtest1111"
    assert redact(f"WARNING:root:password={value}:x")[0] == f"WARNING:root:password={TAG}:x"
    # A ``sed`` body with ``:`` as its delimiter, a quoted binding, a Ruby hash key, a regex
    # group and a search for the log lines stay.
    for text in (
        "sed -i 's:password=.*:password=REDACTED:' app.conf",
        'sed -E \'s:api_key="[A-Za-z0-9]+":api_key="REDACTED":\' cfg',
        '<GoogleMap :api-key="apiKey" />',
        "User.new(:login=>login, :password=>password)",
        r"re.compile(r'(?:password=|token=)(\S+)')",
        "(?i:password=.*?|pwd=.*?)",
        "grep -E 'WARNING:root:password=|WARNING:root:api_key=' app.log",
    ):
        assert redact(text)[0] == text


@pytest.mark.parametrize("drive", ["$env:", "$Env:", "$ENV:"])
def test_a_quoted_value_set_on_the_environment_drive_is_masked(drive: str) -> None:
    value = "FAKEfake0000TESTtest1111"
    # Read as after ``export``: only the value is masked, a blank-led one too.
    for quote in ("'", '"'):
        for written in (value, f" {value}"):
            text = f"{drive}API_KEY={quote}{written}{quote}; ./deploy.ps1"
            assert redact(text)[0] == f"{drive}API_KEY={quote}{TAG}{quote}; ./deploy.ps1"
    args = json.dumps({"command": f'{drive}API_KEY="{value}"'})
    assert redact(args)[0] == json.dumps({"command": f'{drive}API_KEY="{TAG}"'})
    # A ``$`` that is not a whole reference is part of a written value.
    for written in (
        "'$3cr!tPa55w0rdFAKE'",
        '"$-Zq9vLm2Rt7XwFAKE"',
        '"$!Zq9vLm2Rt7XwFAKE"',
        '"$PREFIX-Zq9vLm2Rt7XwFAKE"',
    ):
        quote = written[0]
        text = f"{drive}DB_PASSWORD={written}"
        assert redact(text)[0] == f"{drive}DB_PASSWORD={quote}{TAG}{quote}"
    # An assignment inside a command string is read, a ``\"``-quoted one too.
    nested = f"pwsh -Command \"{drive}API_KEY='{value}'; ./run.ps1\""
    assert redact(nested)[0] == f"pwsh -Command \"{drive}API_KEY='{TAG}'; ./run.ps1\""
    for written in (value, f" {value}"):
        text = f'pwsh -Command "{drive}API_KEY=\\"{written}\\"; ./run.ps1"'
        assert redact(text)[0] == f'pwsh -Command "{drive}API_KEY=\\"{TAG}\\"; ./run.ps1"'
    # A whole reference is not a written value.
    for text in (
        f'{drive}API_KEY="$secret"',
        f'{drive}API_KEY="${{token}}"',
        f'{drive}API_KEY="$(Get-Secret)"',
        f'{drive}API_KEY="$_"',
        f'{drive}GH_TOKEN="$env:GITHUB_TOKEN"',
        f'{drive}API_KEY="$global:apiKey"',
        json.dumps({"command": f'{drive}GH_TOKEN="$env:GITHUB_TOKEN"'}),
    ):
        assert redact(text)[0] == text
    # An empty string clears the variable.
    for text in (
        f"{drive}API_KEY=''; {drive}TOKEN=''",
        f"{drive}API_KEY=''; Write-Output 'ready to go now'",
        f"& {{{drive}GITHUB_TOKEN=''}}; gh auth status; Write-Host ''",
        json.dumps({"command": f"{drive}GITHUB_TOKEN=''\n{drive}NPM_TOKEN=''"}),
    ):
        assert redact(text)[0] == text
    # The drive's string closing right after the ``=`` or the value's opening quote: no value.
    closing = f'lines.append("{drive}GITHUB_TOKEN=" + token + ";")'
    opening = f'lines.append("{drive}GITHUB_TOKEN=\'" + token + "\'")'
    for text in (
        f'Write-Host "{drive}PASSWORD=" + $pw + " done"',
        f"Write-Output '{drive}API_KEY='; Write-Output 'ready'",
        closing,
        json.dumps({"command": closing}),
        f'cmd = "{drive}API_KEY=\'" + api_key + "\'"',
        f"cmd = '{drive}API_KEY=\"' + key + '\"'",
        opening,
        json.dumps({"command": opening}),
    ):
        assert redact(text)[0] == text


@pytest.mark.parametrize("drive", ["$env:", "$Env:", "$ENV:"])
def test_a_plain_quoted_value_on_the_environment_drive_is_masked_with_blanks(drive: str) -> None:
    # No quote, backtick or backslash inside: only the value is masked, with blanks or tabs
    # on one side of the ``=``, both or neither; plain, as a JSON string (where a tab is
    # ``\t``), mid-string before a field holding an apostrophe, and in ``pwsh -Command``.
    blanks = (("", ""), (" ", ""), ("", " "), (" ", " "), ("  ", "  "), ("\t", "\t"), ("\t", ""))
    for quoted in (
        "'FAKEfake0000TESTtest1111'",
        "'$3cr!tPa55w0rdFAKE'",
        '"FAKEfake0000TESTtest1111"',
    ):
        for left, right in blanks:
            line = f"{drive}API_KEY{left}={right}{quoted}; ./deploy.ps1"
            masked = line.replace(quoted[1:-1], TAG)
            assert redact(line)[0] == masked
            assert redact(json.dumps({"command": line}))[0] == json.dumps({"command": masked})
            after = {"error": "It's done"}
            text = json.dumps({"command": f"cd x; {line}", **after})
            assert redact(text)[0] == json.dumps({"command": f"cd x; {masked}", **after})
            if quoted[0] == "'":
                nested = f'pwsh -Command "cd x; {line}"'
                assert redact(nested)[0] == nested.replace(quoted[1:-1], TAG)
    # What stays as written after a glued ``=`` stays with blanks on either side too.
    for eq in (" =", "= ", " = ", "\t=\t"):
        for line in (
            f'{drive}API_KEY{eq}"$secret"',
            f'{drive}GH_TOKEN{eq}"$env:GITHUB_TOKEN"',
            f"{drive}API_KEY{eq}''; Write-Output 'ready to go now'",
            f'{drive}API_KEY{eq}"your-api-key"',
            f"{drive}API_KEY{eq}'<your-api-key>'",
            f"{drive}API_KEY{eq}Read-Host 'key'",
            f'Write-Host "{drive}PASSWORD{eq}" + $pw + " done"',
            f'cmd = "{drive}API_KEY{eq}\'" + api_key + "\'"',
        ):
            for text in (line, json.dumps({"command": line})):
                assert redact(text)[0] == text


@pytest.mark.parametrize("drive", ["$env:", "$Env:", "$ENV:"])
def test_a_drive_value_that_is_no_plain_literal_is_masked_to_its_line_or_json_string_end(
    drive: str,
) -> None:
    # Single- or double-quoted, holding the other quote, a backtick, a backslash, a curly
    # quote or its own quote doubled, also after a scoped variable, with or without a closed
    # string earlier on the line: masked from its opening quote to the end of the line, or,
    # in a JSON record, of the JSON string the drive sits in, by the tag that says so.
    for q, other in (("'", '"'), ('"', "'")):
        for inner in (other, "`", "\\", "\u2019", "\u201d", q * 2):
            for value in (f"ab{inner}cdEFGH12", f"$env:FOO{inner}cdEFGH12"):
                for eq in ("=", " = ", "\t="):
                    for before in ("", 'Write-Host "ok"; '):
                        head = f"{before}{drive}API_KEY{eq}{q}"
                        line = f"{head}{value}{q}; ./deploy.ps1 -Name 'x'"
                        masked = head + TEXT_AFTER_TAG
                        assert redact(line)[0] == masked
                        after = {"error": "It's done"}
                        text = json.dumps({"command": line, **after})
                        assert redact(text)[0] == json.dumps({"command": masked, **after})
    # Unclosed, or on a line that reads as no JSON record (a log line opening with ``[``, a
    # timestamp or ``["``, where no JSON member follows a quote in the value, also more than
    # 1024 characters on): to the end of the line, which a line break ends, streamed as in one
    # piece; at most 512 characters.
    cut = f"{drive}API_KEY = 'ab''cdEFGH12'"
    for text in (
        f"{drive}API_KEY = 'abcdEFGH12\n",
        f"{drive}API_KEY = 'abcdEFGH12''; echo it's fine",
        f"[INFO] \"run {drive}PASSWORD='p\"w''Secr3tPassw0rd'; next",
        f"[\"run {drive}PASSWORD='p\",w''Secr3tPassw0rd'; next",
        f"[12:00:01] \"run {drive}PASSWORD = 'Secr3t''x\", Passw0rdTail'; next",
        f'[2026-12-22 01:31:17] "run {drive}DB_PASSWORD = "kX9abc`"}}mQ2pL7vR"; next',
        f"[INFO] {'[' * 1100}\"run {drive}PASSWORD = 'Secr3t''x\", Passw0rdTail'; next",
        f'[1] "run {drive}DB_PASSWORD = "kX9abc`", then mQ2pL7vR"; next',
        f"[1] \"run {drive}PASSWORD = 'ab''cdEF\", 1xyzSECRET'; next",
    ):
        eq = text.index("=", text.index(drive))
        opener = min(i for i in (text.find("'", eq), text.find('"', eq)) if i >= 0)
        whole = redact(text)
        assert whole[0] == text[: opener + 1] + TEXT_AFTER_TAG + text[len(text.rstrip("\n")) :]
        s = StreamRedactor()
        out = "".join(s.feed(text[i : i + 16]) for i in range(0, len(text), 16))
        assert (out + s.flush(), s.spans) == whole
    # One the end of the text cuts before any quote, backtick, backslash or line end (a
    # streamed piece cut there) is read as any quoted value, here not at all, as main reads it.
    for text in (
        f"{drive}API_KEY = 'abcdEFGH12",
        f"{drive}API_KEY='abcdEFGH12",
        f'Run {drive}GH_TOKEN = "$env:GITHUB',
        f'Set {drive}OPENAI_API_KEY = "your-api',
    ):
        assert redact(text)[0] == text
    assert (
        redact(f"{cut}\nWrite-Host done")[0]
        == f"{drive}API_KEY = '{TEXT_AFTER_TAG}\nWrite-Host done"
    )
    text = f"{cut}; " + "x" * 600
    start = text.index("ab''")
    assert redact(text)[0] == text[:start] + TEXT_AFTER_TAG + text[start + 512 :]
    # Fewer than 6 characters to mask before the line end: read as any quoted value, here not
    # at all; before a JSON string's end, masked.
    for text in (f"{drive}API_KEY = '\nWrite-Host done", f"{drive}API_KEY='ab\"c"):
        assert redact(text)[0] == text
    text = json.dumps({"c": f"{drive}API_KEY = 'ab''c"})
    assert redact(text)[0] == json.dumps({"c": f"{drive}API_KEY = '{TEXT_AFTER_TAG}"})
    # A line of such assignments, also in one JSON string: each value is masked up to the next
    # assignment, which is read on its own, so a stream sends the line as it comes.
    for glue, d in ((" = ", drive), ("=", drive), (" = ", "\uff04" + drive[1:])):
        line = f"{d}API_KEY{glue}'ab''cdEFGH12'; " * 200
        for text in (line, json.dumps({"c": line}, ensure_ascii=False)):
            whole = redact(text)
            assert "cdEFGH12" not in whole[0]
            assert whole[0].count(TEXT_AFTER_TAG) == 200
            s = StreamRedactor()
            outs = [s.feed(text[i : i + 200]) for i in range(0, len(text), 200)]
            assert ("".join(outs) + s.flush(), s.spans) == whole
            assert all(outs[1:])
    # A JSON record, compact or indented (a member on its own line), also one whose line
    # starts more than 512 or more than 1024 characters (a stream's look-behind) before the
    # drive or that escapes a character as ``\u00e9``: to the end of its JSON string, so the
    # record still parses, streamed as in one piece.
    for value in ("ab''cdEFGH12", "caf\u00e9cdEFGH12"):
        command = f"cd x; {drive}API_KEY = '{value}'; ./deploy.ps1"
        for pad in (600, 1100):
            record = {"output": "y" * pad, "command": command, "error": "It's done"}
            for indent in (None, 2):
                text = json.dumps(record, indent=indent)
                whole = redact(text)
                assert json.loads(whole[0]) == {
                    **record,
                    "command": f"cd x; {drive}API_KEY = '{TEXT_AFTER_TAG}",
                }
                for size in (1, 64):
                    s = StreamRedactor()
                    out = "".join(s.feed(text[i : i + size]) for i in range(0, len(text), size))
                    assert (out + s.flush(), s.spans) == whole
    # A spaced value left open in its JSON string, or opening with another assignment: to the
    # end of that string.
    for command in (f"{drive}API_KEY = 'abc\"dEFGH12", f"{drive}API_KEY = '{drive}X=''SECRET99'"):
        record = {"command": command, "x": {"y": "it's"}}
        out = json.loads(redact(json.dumps(record))[0])
        assert out == {**record, "command": f"{drive}API_KEY = '{TEXT_AFTER_TAG}"}
    # Past the JSON string as far as a glued value is read after ``export``.
    text = json.dumps({"command": f"cd x; {drive}API_KEY='ab\"cdEFGH12", "next": "it'"})
    assert redact(text)[0] == text[: text.index("ab")] + TEXT_AFTER_TAG + "'\"}"
    # A plain value of 512 characters is a literal; one of 513 is masked 512 characters on.
    for q in ("'", '"'):
        for eq in ("=", " = "):
            for n in (512, 513):
                head, value = f"{drive}API_KEY{eq}{q}", synth(n)
                masked = TAG if n == 512 else TEXT_AFTER_TAG + value[512:]
                assert redact(f"{head}{value}{q}; x")[0] == f"{head}{masked}{q}; x"
    # The JSON string after the drive's still open 512 characters on is the next item or
    # member: the record keeps its items and members, whole and streamed.
    command, tagged = f"{drive}API_KEY = 'ab''cdEFGH12'", f"{drive}API_KEY = '{TEXT_AFTER_TAG}"
    for record, kept in (
        (["-Command", f"{command}; ./deploy.ps1", "y" * 600], ["-Command", tagged, "y" * 600]),
        ({"command": command, "k" * 600: 1}, {"command": tagged, "k" * 600: 1}),
    ):
        text = json.dumps(record)
        whole = redact(text)
        assert json.loads(whole[0]) == kept
        for size in (1, 64):
            s = StreamRedactor()
            out = "".join(s.feed(text[i : i + size]) for i in range(0, len(text), size))
            assert (out + s.flush(), s.spans) == whole
    # A line not read back to its start: a string still open 512 characters on is no next
    # item, so the mask runs on past the quote.
    text = "[INFO] " + "w" * 600 + f" {drive}API_KEY = 'ab\", \"cdEFGH12'; " + "z" * 600
    start = text.index('ab"')
    whole = redact(text)
    assert whole[0] == text[:start] + TEXT_AFTER_TAG + text[start + 512 :]
    s = StreamRedactor()
    out = "".join(s.feed(text[i : i + 64]) for i in range(0, len(text), 64))
    assert (out + s.flush(), s.spans) == whole
    # There, a mask cut 512 characters on never splits a JSON escape, so the record parses.
    for item in ('q"' * 400, "q\\" * 400):
        text = json.dumps(["y" * 600 + f" {drive}API_KEY = 'ab``cdx'; x", item])
        whole = redact(text)
        head = "y" * 600 + f" {drive}API_KEY = '{TEXT_AFTER_TAG}"
        assert json.loads(whole[0])[0].startswith(head)
        s = StreamRedactor()
        out = "".join(s.feed(text[i : i + 64]) for i in range(0, len(text), 64))
        assert (out + s.flush(), s.spans) == whole
    # A backslash right before a line end escapes nothing: the mask, and a JSON string read
    # after a quote in the value, end at that line end, so the next line stays whole.
    for value, after in (("C:\\keys\\", "Write-Host done; " + "q" * 700), ('ab", "C:\\', '"], 1')):
        text = "[INFO] " + "w" * 600 + f" {drive}API_KEY = '{value}\n{after}"
        whole = redact(text)
        assert whole[0] == text[: text.index(value)] + TEXT_AFTER_TAG + "\n" + after
        for size in (1, 64):
            s = StreamRedactor()
            out = "".join(s.feed(text[i : i + size]) for i in range(0, len(text), size))
            assert (out + s.flush(), s.spans) == whole


@pytest.mark.parametrize("drive", ["$env:", "$Env:"])
def test_a_flat_subexpression_on_the_drive_stays_as_written(drive: str) -> None:
    # One ``$( ... )`` with no quote, backtick, ``$`` or bracket inside, also holding a
    # backslash, names a command: as written, glued or spaced, plain and in JSON, whole and
    # streamed. Any other lookup, and one whose closing quote is doubled, is masked.
    for eq in ("=", " = ", "\t=\t"):
        for value in ("$(Get-Content .\\key.txt)", "$(Get-Secret -Name OpenAI -AsPlainText)"):
            line = f'{drive}API_KEY{eq}"{value}"; python app.py'
            for text in (line, json.dumps({"command": line, "cwd": "C:/w"})):
                assert redact(text)[0] == text
                s = StreamRedactor()
                out = "".join(s.feed(text[i : i + 7]) for i in range(0, len(text), 7))
                assert out + s.flush() == text
        head = f'{drive}API_KEY{eq}"'
        for value in ('$(Get-Content .\\k)""ab12cdEFGH', "$(Get-Secret -Name 'x')", "$($k)\\x"):
            line = f'{head}{value}"; python app.py'
            assert redact(line)[0] == head + TEXT_AFTER_TAG


def test_a_string_after_the_value_that_holds_its_closing_quote_is_no_next_item() -> None:
    # On a line opening with ``["``, a single-quoted value holding ``", "``: the string after
    # that quote, cut by the text end or open 512 characters on, holds a quote that closes
    # the value (``'`` or a curly one), so it is the rest of the value, not the next item.
    for closer in ("'", "\u2019"):
        for tail in (" then more log text", " " + "z" * 600):
            text = f'["run $env:PASSWORD = \'pq", "Secr3tPassw0rd{closer}{tail}'
            whole = redact(text)
            assert whole[0].startswith(f"[\"run $env:PASSWORD = '{TEXT_AFTER_TAG}")
            assert "Secr3t" not in whole[0]
            s = StreamRedactor()
            out = "".join(s.feed(text[i : i + 64]) for i in range(0, len(text), 64))
            assert (out + s.flush(), s.spans) == whole


def test_a_full_width_opening_quote_on_a_json_line_is_masked_not_failed() -> None:
    # The CJK pass reads a full-width ``＇`` as a quote: on a JSON line the value is masked to
    # the end of its JSON string, the record parses, and the text is not replaced whole.
    for text in (
        '{"c": "$env:API_KEY = \uff07ab\'\'cdefgh; run", "x": "y"}',
        '["pwsh", "-c", "$env:PASSWORD = \uff07it\'\'s-secret; run", "-NoProfile"]',
    ):
        whole = redact(text)
        assert (
            TEXT_AFTER_TAG in whole[0] and "cdefgh" not in whole[0] and "s-secret" not in whole[0]
        )
        assert len(json.loads(whole[0])) == len(json.loads(text))
        s = StreamRedactor()
        out = "".join(s.feed(text[i : i + 7]) for i in range(0, len(text), 7))
        assert (out + s.flush(), s.spans) == whole


@pytest.mark.parametrize(
    ("inner", "masked"),
    [
        ('echo "password={v}"', 'echo "password={t}"'),
        ('curl -d "user=x password={v}"', 'curl -d "user=x password={t}"'),
        ('run "a=1;password={v}"', 'run "a=1;password={t}"'),
        # A backslash written after the value is masked with it, as on main.
        ("q password={v}\\", "q password={t}"),
        ("q password={v}\\'s", "q password={t}'s"),
    ],
)
def test_an_assignment_in_a_quoted_string_stays_inside_it(inner: str, masked: str) -> None:
    value = "FAKEfake0000TESTtest1111"
    out = redact(json.dumps({"cmd": inner.format(v=value)}))[0]
    assert json.loads(out) == {"cmd": masked.format(t=TAG)}
    # The quote after the ``=`` ends the string the key sits in: no value there.
    code = 'log("password=" + pass_v2 + "!")'
    for text in (code, json.dumps({"c": code})):
        assert redact(text)[0] == text


@pytest.mark.parametrize(
    "value", ["my-secret-pw", "see the vault", "${DB_PASSWORD}", "$db_password"]
)
def test_words_and_references_after_a_label_stay(value: str) -> None:
    for text in (f"DB_PASSWORD={value}", f'{{"password": "{value}"}}'):
        assert redact(text)[0] == text


@pytest.mark.parametrize(
    "value", ["kerberos", "see-the-vault", "shortvalue", "correct-horse-battery"]
)
def test_plain_words_after_a_password_label_are_masked(value: str) -> None:
    """One word, or words naming nothing an example names, can be a real password."""
    assert redact(f"DB_PASSWORD={value}\n")[0] == f"DB_PASSWORD={TAG}\n"


def test_stays_visible_known_gap_a_listed_name_inside_a_longer_one() -> None:
    """``9DB_PASSWORD`` and ``MY_DB_PASSWORD`` are not ``DB_PASSWORD``: names are equal or
    not read."""
    for text in ("9DB_PASSWORD=ordinary", "MY_DB_PASSWORD=ordinary"):
        assert redact(text)[0] == text


def test_a_long_lower_case_value_is_generated_and_masked() -> None:
    assert redact("SMTP_PASSWORD=qwhzkxmvbnlptrsd")[0] == f"SMTP_PASSWORD={TAG}"


_DOCUMENTED_TOKEN_EXAMPLE = named_cases(
    "test_a_documented_token_example_stays",
    "text",
    [
        "SLACK_BOT_TOKEN=xoxb-your-bot-token",
        "xoxb-slack-bot-token-goes-here",
        "GITHUB_TOKEN=ghp_" + "x" * 36,
        "sk_live_" + "x" * 24,
        "STRIPE_SECRET_KEY=sk_test_YOUR_KEY_HERE",
    ],
)


def test_an_unlisted_name_in_a_url_query_stays() -> None:
    url = f"https://h.example.test/x?a=1&X-Amz-Credential={synth(30, ALNUM, 73)}&b=2"
    assert redact(url)[0] == url


# ── Command lines and .netrc ──


@pytest.mark.parametrize(
    ("text", "expected", "rule"),
    [
        ("mysql -u root -pS3cretPass1 db", f"mysql -u root -p{TAG} db", "cli.mysql_password"),
        (
            "mysqldump --password=S3cretPass1 db",
            f"mysqldump --password={TAG} db",
            "cli.mysql_password",
        ),
        (
            "kubectl exec -it db -- mysql -uroot -p'S3cret Pass1'",
            f"kubectl exec -it db -- mysql -uroot -p'{TAG}'",
            "cli.mysql_password",
        ),
        (
            "docker login -u bot --password S3cretPass1 r.example.test",
            f"docker login -u bot --password {TAG} r.example.test",
            "cli.docker_login_password",
        ),
        (
            "sudo docker login -u bot -p=S3cretPass1 r.example.test",
            f"sudo docker login -u bot -p={TAG} r.example.test",
            "cli.docker_login_password",
        ),
    ],
)
def test_a_command_line_password(text: str, expected: str, rule: str) -> None:
    assert redact(text)[0] == expected
    assert _secret_rules(text) == [rule]


_FLAG_THAT_IS_NO_PASSWORD = named_cases(
    "test_a_flag_that_is_no_password_stays",
    "text",
    [
        "mysql -u root -p mydb",
        "mysql -u root -p",
        "mysql -P3306 -h db.example.test",
        "ssh -p2222 host.example.test",
        "echo -pS3cretPass1",
        "mkdir -pS3cretPass1 && mysql -u root -p db",
        "docker run -p 8080:80 nginx",
        "docker push -p S3cretPass1",
        "docker login --password-stdin r.example.test",
    ],
)


def test_a_netrc_default_entry() -> None:
    text = "default login anonymous password S3cretPass1"
    assert redact(text)[0] == f"default login anonymous password {TAG}"
    assert _secret_rules(text) == ["netrc.password"]


_TEXT_THAT_IS_NO_NETRC_PASSWORD = named_cases(
    "test_text_that_is_no_netrc_password_stays",
    "text",
    [
        "machine h.example.test login bob password",
        "password S3cretPass1 alone",
        "the host login is bob, password S3cretPass1",
        "machine h.example.test login bob password your-password",
    ],
)


def test_a_basic_value_with_a_placeholder_password_stays() -> None:
    for pair in (b"username:password", b"user:password", b"admin:changeme"):
        text = "Authorization: Basic " + base64.b64encode(pair).decode()
        assert redact(text)[0] == text
    value = base64.b64encode(b"svc:Xy7abQ29zzLL").decode()
    assert redact(f"Authorization: Basic {value}")[0] == f"Authorization: Basic {TAG}"


# ── Private keys: the body only ──


def test_a_private_key_keeps_its_armour_lines_and_stays_a_fixed_point() -> None:
    once = redact(f"{PEM_BEGIN}\n{PEM_BODY}\n{PEM_END}")[0]
    assert once == f"{PEM_BEGIN}\n{TAG}\n{PEM_END}"
    assert redact(once)[0] == once
    assert _secret_rules(once) == []


def test_an_empty_block_has_no_body_to_mask() -> None:
    text = f"{PEM_BEGIN}\n{PEM_END}"
    assert redact(text)[0] == text


def test_a_text_cut_inside_the_end_line_masks_the_body_alone() -> None:
    text = f"{PEM_BEGIN}\n{PEM_BODY}\n{PEM_END[:12]}"
    assert redact(text)[0] == f"{PEM_BEGIN}\n{TAG}\n{PEM_END[:12]}"
    assert _secret_rules(text) == ["pem.private_key_unterminated"]


# ── The table ──


def test_the_loader_refuses_a_name_shape() -> None:
    """A known-key row lists its names; a field that reads a name's words is refused."""
    base = dict(next(r for r in ROWS if r["id"] == "labelled.secret"))
    for extra in (
        {"name_words": ["pass"]},
        {"name_pairs": [["api", "key"]]},
        {"not_secret_before": {"token": ["next"]}},
        {"path_words": ["pwd"]},
    ):
        with pytest.raises(TableError, match="unknown field"):
            build_table([{**base, **extra}])
    netrc = dict(next(r for r in ROWS if r["id"] == "netrc.password"))
    with pytest.raises(TableError, match="reads no names"):
        build_table([{**netrc, "names": ["password"]}])


# ── Short values, a short curl password ──


@pytest.mark.parametrize("name", ["password", "secret"])
def test_a_short_value_after_a_listed_name_is_masked(name: str) -> None:
    assert redact(f"{name}=FAKEpw1")[0] == f"{name}={TAG}"


def test_a_four_character_curl_user_password_is_masked() -> None:
    assert redact("curl -u u:Zx9a http://h/")[0] == f"curl -u u:{TAG} http://h/"


_ORDINARY_TEXT = named_cases(
    "test_ordinary_text_is_not_masked",
    "text",
    [
        "token count=5",
        "password=x1",
        "tokenizer=fast",
        "token=words like this",
    ],
)


@pytest.mark.parametrize(
    "text",
    [
        *_DOCUMENTED_TOKEN_EXAMPLE,
        *_FLAG_THAT_IS_NO_PASSWORD,
        *_TEXT_THAT_IS_NO_NETRC_PASSWORD,
        *_ORDINARY_TEXT,
    ],
)
def test_text_that_holds_no_credential_stays(text: str) -> None:
    assert redact(text)[0] == text


def test_a_short_token_value_is_masked() -> None:
    assert redact("token=FAKEpw1")[0] == f"token={TAG}"


@pytest.mark.parametrize("name", ["password", "token"])
def test_a_short_elided_example_stays(name: str) -> None:
    assert redact(f"{name}=sk-...")[0] == f"{name}=sk-..."


_SHORT_REAL_LOOKING_HEAD = named_cases(
    "test_a_short_real_looking_value_cut_by_an_ellipsis_is_masked",
    "head",
    ["hunter2", "Ab3xY9q", "Zq81Lm"],
)

_VERY_SHORT_HEAD = named_cases(
    "test_a_very_short_value_cut_by_an_ellipsis_is_masked", "head", ["lemon", "abc12", "a.b.c"]
)

_SHORT_WORD_AND_SEPARATOR_HEAD = named_cases(
    "test_a_short_word_and_separator_cut_by_an_ellipsis_is_masked",
    "head",
    [
        "lemon-",
        "lemon_",
        "lemon=",
        "Ab3xY9-",
        "sk-ant-lemon",  # a vendor stub, then a word
        "sk-proj-lemon",
        "sk--lemon",  # a doubled separator after the stub
    ],
)


@pytest.mark.parametrize("ellipsis", ["...", "\u2026"])
@pytest.mark.parametrize("name", ["password", "secret"])
@pytest.mark.parametrize(
    "head", [*_SHORT_REAL_LOOKING_HEAD, *_VERY_SHORT_HEAD, *_SHORT_WORD_AND_SEPARATOR_HEAD]
)
def test_a_short_head_cut_by_an_ellipsis_is_masked(name: str, head: str, ellipsis: str) -> None:
    assert redact(f"{name}={head}{ellipsis}")[0] == f"{name}={TAG}"


@pytest.mark.parametrize("ellipsis", ["...", "\u2026"])
@pytest.mark.parametrize("name", ["password", "secret"])
def test_an_empty_head_before_an_ellipsis_stays(name: str, ellipsis: str) -> None:
    text = f"{name}={ellipsis}"
    assert redact(text)[0] == text


@pytest.mark.parametrize("ellipsis", ["...", "\u2026"])
@pytest.mark.parametrize(
    "stub",
    ["sk-", "sk-ant-", "sk-proj-", "ghp_", "hf_", "npm_", "AKIA", "github_pat_", "AROA"],
)
def test_a_vendor_prefix_stub_stays(stub: str, ellipsis: str) -> None:
    text = f"password={stub}{ellipsis}"
    assert redact(text)[0] == text


def test_the_elided_stub_set_is_read_from_the_prefix_table() -> None:
    from kiro_crew.security.redaction_structured.known_key import (
        _ELIDED_STUB_SEPARATORS,
        _ELIDED_VENDOR_PREFIXES,
    )

    expected = set()
    for row in ROWS:
        for prefix in row.get("prefixes", ()):
            if len(prefix) < 3:
                continue
            if prefix.endswith(tuple(_ELIDED_STUB_SEPARATORS)):
                prefix = prefix[:-1]
            expected.add(prefix.lower())
    assert expected
    assert _ELIDED_VENDOR_PREFIXES == expected


@pytest.mark.parametrize("ellipsis", ["...", "\u2026"])
def test_a_long_token_cut_by_an_ellipsis_is_masked(ellipsis: str) -> None:
    cut = github_classic()[:20] + ellipsis
    assert redact(f"token={cut}")[0] == f"token={TAG}"


def _repeat(unit: str) -> object:
    return lambda n: (unit * (n // len(unit) + 1))[:n]


@pytest.mark.parametrize(
    "unit",
    [
        "the author said token auth pass api access private key_id=x\n",
        "MY_TOKEN=abc123XYZ789qq DB_PASSWORD: Xk29aLmQ0pZr7Tb\n",
        "mysql -p -pS3cretPass1 docker login -p S3cretPass1 password S3cretPass1\n",
        "machine h login u password S3cretPass1 ",
    ],
)
def test_the_new_anchors_stay_linear(unit: str) -> None:
    assert_linear_work(_repeat(unit), redact)  # type: ignore[arg-type]


@pytest.mark.parametrize("lead", ["query,", "q ", "q;", "q("])
def test_a_fixed_shape_key_after_an_opener_with_a_blank_after_the_equals_is_masked(
    lead: str,
) -> None:
    secret = aws_secret(1)
    out = redact(f"{lead}SecretAccessKey= {secret}")[0]
    assert secret not in out
