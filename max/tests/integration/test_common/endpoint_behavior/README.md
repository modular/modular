# Endpoint behavior tests

This directory holds the framework for endpoint behavior tests: tests that
send requests to an OpenAI-compatible endpoint and record what it does. The
framework is a pytest plugin. It gives every test exactly one row in a
results file and judges each row against a baseline.

Read this page before you write a behavior test or change the plugin. When
you change what the plugin does, change this page in the same commit.

## How a run works

A run is one pytest session with the plugin loaded. It has these steps:

1. The plugin checks the session settings and every collected test, and it
   reads the model profile if the run names one. An invalid test
   declaration or malformed profile stops the run before any request.
2. The plugin sends one health check to the endpoint. If it fails, no test
   runs. A health check is one chat request with the message `ping` and one
   output token.
3. Each test runs, reports one result, and gets one row in the results file.
   After each test the plugin sends another health check. A test that stops
   before the plugin's own setup is done gets none, and the check then comes
   before the next test. That can happen if an override has the wrong
   type or a fixture of class, module or session scope fails. A test
   whose own fixture of function scope fails still gets its check.
4. The plugin judges each result against its baseline and writes the
   conclusion of the run: pass, fail or incomplete.

A test observes and the baseline judges. A test never decides whether its
own result is correct for one model.

Each test declares a default. The plugin judges the observation once,
against the profile's override if it has one, or the default otherwise.
See [Model profiles](#model-profiles).

## Write a test

A behavior test is an `async def` pytest function with one typed marker.
It takes the `report` fixture, calls `report(value, message)` exactly once
and returns `None`. The message is optional.

```python
from test_common.endpoint_behavior.markers import behavior, group, one_of
from test_common.endpoint_behavior.plugin import Report
from test_common.endpoint_client.client import EndpointClient

QUESTION = [{"role": "user", "content": "What is the weather in Paris?"}]


@group(description="Tool calling through the chat completions API")
class TestToolCalling:
    @behavior.category(default=one_of("tool_call"))
    async def test_required_tool_response(
        self, client: EndpointClient, report: Report
    ) -> None:
        """Reports how the endpoint answers a required tool call."""
        response = await client.chat(
            QUESTION, tools=[WEATHER_TOOL], tool_choice="required"
        )
        if not response.ok:
            report(f"rejected_{response.status}", response.error_message)
            return
        assert response.choices, "missing completion choice"
        if response.tool_calls:
            report("tool_call")
        elif response.content:
            report("text")
        else:
            report("empty")
```

A profile that expects `text` passes on a text reply and fails on a tool
call or an HTTP 400. A boolean for the presence of a tool call would
lose the distinction between a text reply and a rejection.

The [example suite](example_suite/) has a complete test and profile.
Run it against a compatible endpoint from the repository root.

```bash
suite=//max/tests/integration/test_common/endpoint_behavior/example_suite
./bazelw run "$suite" -- --url http://localhost:8000 --profile example-model
```

The suite in `max/tests/integration/accuracy/endpoint_behavior` is written
with the plugin, and it runs against real endpoints. The file
`specimens/specimen_pass.py` is a small suite that the framework's own tests
run, so it always works with the current plugin.

### The marker

Choose the marker for the type of observation. Give it a required
`default` and describe what the test observes in the first paragraph of
its docstring. The plugin uses that paragraph as the description in the
summary and the results file. A number can also declare a unit, as in
`@behavior.number(default="[1, 512]", unit="tokens")`.

Only a profile can defer a decision. See [Pending results](#pending-results).

### Result types and baselines

The following table lists the three result types.

| Marker               | Value passed to `report()` | Default                              | Matches when         |
|----------------------|----------------------------|--------------------------------------|----------------------|
| `@behavior.verdict`  | A boolean                  | `True` or `False`                    | The values are equal |
| `@behavior.number`   | A finite integer or float  | An interval as a string              | The value is inside  |
| `@behavior.category` | A nonempty string          | `one_of("a", "b")` or `none_of("c")` | The label is allowed |

Import `one_of` and `none_of` from `test_common.endpoint_behavior.markers`.
The first lists the labels to accept and the second lists those to exclude.

Choose the type from what the test can observe:

- Use a verdict when there are two outcomes, such as whether the
  response includes token usage.
- Use a number for a count, a measurement or a pass rate. A pass rate is a
  number from 0 to 1.
- Use a category when there are several named outcomes, such as a request
  that the server may reject, truncate or accept.

A number baseline is an interval in the standard notation, written as a
string. A square bracket includes the end and a round bracket excludes it.
The gate compares integer bounds exactly. A decimal point or exponent
makes the bound a floating-point number.

| Baseline       | Meaning                               |
|----------------|---------------------------------------|
| `"[0.95, 1]"`  | From 0.95 to 1, with both ends        |
| `"[41, 41]"`   | Exactly 41                            |
| `"(0, 1]"`     | Above 0 and up to 1, with 1           |
| `"[0, 200)"`   | From 0 up to 200, with 0, without 200 |
| `"[100, inf)"` | 100 or more                           |

Both ends are limits. A value above the upper end does not match, so
`"[0.95, 1]"` fits a pass rate and not a count or a time.

Import `ANY` from `test_common.endpoint_behavior.markers` for an
unrestricted default, such as `@behavior.number(default=ANY)`. Write
`any` in YAML. A valid observation then has outcome `observe_only`.
A profile can override this default with a concrete rule.

`report()` takes an optional message as its second argument. The
message is a note for the person who reads the result, such as the counts
behind a pass rate. It is recorded as text, so you can pass an exception.

### Groups and test ids

A test class or a test module is a group. The `@group` marker describes it:
put it on a class, or assign it to `pytestmark` in a module.

The group of a test is the nearest class or module that has a `@group`
marker. Without a marker, it is the class of the test, or the module if the
test is not in a class. So a class without its own marker, in a module that
has one, belongs to the group of the module.

The group name comes from the first of these that applies:

1. The `name` argument of the marker.
2. For a class, the class name without `Test`, in snake case:
   `TestToolCalling` gives `tool_calling`.
3. For a module, the file name without `test_`: `test_chat.py` gives `chat`.

A test id is the group name, a slash, and the function name without
`test_`, such as `tool_calling/required_tool_response`. The id does not hold
the file path, so you can move a file without changing ids. A parametrized
test has one id for each parameter, such as
`sampling/temperature_is_accepted[zero]`.

Keep the id when the measurement stays the same. Give a changed
measurement a new id and review its baseline separately.

An id is a key in a baseline file and a name on the command line, so its
characters are limited:

- A group name and a test name have lower case letters, digits and
  underscores.
- A parameter id has those and hyphens.

### Fixtures

The plugin provides four fixtures:

- `client`: the one `EndpointClient` of the run. Every test and every
  fixture uses the same client.
- `report`: takes the one result of the test.
- `profile`: the parameters of the run's model profile, such as
  `profile.max_context_length`. A test reads them as inputs.
- `rng`: a `random.Random` for the random inputs of the test. See
  [Use random inputs](#use-random-inputs).

`client` and `profile` have session scope, so a fixture of any scope can
take them. `report` and `rng` belong to one test, so a fixture of class,
module or session scope cannot take them.

You can write your own fixtures at any scope. They must be `async def` if
they use the client.

## Patterns

These examples show the cases that are easy to get wrong.

### Observe, do not judge

Report what the endpoint did. Do not assert that it did the right thing.

```python
# Let the baseline decide whether a missing usage count is acceptable.
report(response.usage is not None)

# This turns a missing usage count into an error.
assert response.usage is not None
report(True)
```

Use `assert` only for a step that must hold before the test can observe
anything. A failed `assert` gives the test status `error`, and an error
never matches a baseline.

### Report a rejection as a category

The client returns a rejection, such as a 400 status, as a response. Read
the status and report which outcome happened.

```python
@behavior.category(default=one_of("rejected"))
async def test_over_length_request(client, report):
    """Reports how the server handles a request over the context limit."""
    response = await client.chat(LONG_PROMPT)
    if response.status == 400:
        report("rejected", response.error_message)
    elif response.ok:
        report("accepted")
    else:
        report(f"rejected_{response.status}", response.error_message)
```

### Observe a failure of the endpoint

The client raises an `EndpointError` when the endpoint itself fails.
Let the exception reach the plugin. For example, if a stream ends before
the `[DONE]` marker, `chat_stream()` raises `StreamError` and the test gets
status `error`. A profile cannot accept an incomplete stream as a valid
observation. Both exceptions are in `test_common.endpoint_client.responses`.

```python
@behavior.category(default=one_of("stop"))
async def test_stream_finish_reason(client, report):
    """Reports the finish reason of a completed stream."""
    stream = await client.chat_stream(QUESTION)
    report(stream.finish_reason or "none")
```

### Share one request between tests

Send an expensive request once in a class-scoped fixture. Each test of the
class reports one aspect of what the fixture returns.

```python
@group(description="One streamed request", name="streaming")
class TestStream:
    @pytest.fixture(scope="class")
    async def stream(self, client):
        return await client.chat_stream(
            QUESTION, stream_options={"include_usage": True}
        )

    @behavior.category(default=one_of("stop"))
    async def test_finish_reason(self, stream, report):
        """Reports the finish reason of the stream."""
        report(stream.finish_reason or "none")

    @behavior.verdict(default=True)
    async def test_reports_usage(self, stream, report):
        """Reports whether the stream includes token usage."""
        report(stream.usage is not None)
```

A test must not depend on a test that ran before it. Take shared state from
a fixture, so that a test still works when it is selected alone.

### Report a pass rate

A test that samples model output flakes if it reports one verdict. Write a
loop, report the fraction as a number, and put the counts in the message.

```python
ATTEMPTS = 10


@behavior.number(default="[0.9, 1]", unit="fraction")
async def test_tool_arguments_parse(client, report):
    """Reports the fraction of attempts with valid JSON arguments."""
    passed = 0
    for _ in range(ATTEMPTS):
        response = await client.chat(
            QUESTION, tools=[WEATHER_TOOL], tool_choice="required"
        )
        passed += arguments_parse(response)
    report(passed / ATTEMPTS, f"{passed} of {ATTEMPTS}")
```

The baseline is an interval on the fraction and not on a count, so it stays
valid when you change the number of attempts.

`attempts` in `attempts.py` writes the loop for you. It runs one attempt
several times, one after the other, and counts the passes:

```python
from test_common.endpoint_behavior.attempts import attempts


@behavior.number(default="[0.9, 1]", unit="fraction")
async def test_tool_arguments_parse(client, report):
    """Reports the fraction of attempts with valid JSON arguments."""

    async def attempt() -> bool:
        response = await client.chat(
            QUESTION, tools=[WEATHER_TOOL], tool_choice="required"
        )
        assert response.tool_calls, "no tool call in the response"
        return arguments_parse(response)

    tally = await attempts(ATTEMPTS, attempt)
    assert tally.api_errors == 0, tally.summary
    report(tally.rate, tally.summary)
```

HTTP 429 is the only nonfatal API error. It consumes one attempt and adds
one to `tally.api_errors`. The loop continues with the next scheduled
attempt without retrying the request or adding a replacement attempt.
In a multi-turn attempt, a 429 on any turn ends that attempt.

The test author decides how many observations are enough. The example
above requires all ten. A test that allows a smaller sample could instead
check `assert tally.observed >= 8, tally.summary` before reporting. With
seven passes, one failed assertion and two rate limits, the rate is 7/8.
The stricter check above gives the test status `error` and keeps the
counts in the error message.

To pace requests, use `await attempts(10, attempt, delay_seconds=0.5)`.
The delay starts when an attempt ends, including after a 429. There is
no wait before the first attempt or after the last. The default is zero.

The following rules apply to an attempt:

- It passes when it returns `True`. It fails when it returns `False` or
  when an `assert` in it fails. Any other return value raises a
  `TypeError`, so an attempt that forgets its `return` does not count as a
  pass or as a failure.
- An `assert` that fails in a function the attempt calls counts too. That
  lets attempts share a check as a function. It also holds for an `assert`
  of a library, which the loop cannot tell from one of yours.
- Every `EndpointError` except an `EndpointRefused` with status 429 stops
  the loop immediately and gives the test status `error`.
- Any other exception is not a failed attempt either. It leaves the loop as an
  `AttemptError`, and the test gets status `error`. Such an exception is most
  often a mistake in the test, and a pass rate of 0 from a test that observed
  nothing would match a baseline of `"[0, 0]"` or `any`. The error of the row
  names the attempt, and the `location` of the row is the line in the attempt
  that raised:

  ```text
  test_common.endpoint_behavior.attempts.AttemptError: attempt 4 of 10 raised, after 3 of 3 passed: KeyError: 'arguments'
  ```

- So an attempt that can get output that it cannot read, such as arguments
  that are not JSON, turns that into `False` or a failed `assert` itself.
  Without that, one such response ends the test with status `error`.
- `tally.summary` reports how many observations passed. It includes the
  API error count when nonzero and the first failed assertion, if any.
  An attempt that returns `False` has no message, so it can fail before
  the attempt named in the summary.
- The message of an attempt is the first line of its exception, cut at 200
  characters. pytest adds the values of a failed `assert` on further lines,
  and a row is not the place for a response. The whole response is in
  `client.exchanges`.
- `tally.outcomes` holds each attempt in order. Its `passed` field is
  `True`, `False`, or `None` for a nonfatal API error. The attempt's
  `message` retains the specific error.
- `tally.total` counts every attempt. `tally.observed` counts `tally.passed`
  plus `tally.failed`, excluding `tally.api_errors`. The rate is
  `tally.passed / tally.observed`. Reading `tally.rate` with zero
  observations raises `ValueError`.
- `attempts` raises `ValueError` for a count below 1 or a negative or
  nonfinite delay.

With no rate limits, all ten attempts count toward the pass rate.

```text
7 of 10. First failed assertion, attempt 3: AssertionError: no tool call in the response
```

If two of the ten attempts return HTTP 429, the summary counts passes
out of eight observations and API errors out of all ten attempts.

```text
7 of 8 passed. API errors on 2 of 10 attempts. First failed assertion, attempt 3: AssertionError: no tool call in the response
```

### Parametrize with explicit ids

Give each parameter an id when pytest's own id has characters that an id
does not allow, such as the dot in `0.5`.

```python
@pytest.mark.parametrize(
    "temperature",
    [pytest.param(0.0, id="zero"), pytest.param(0.5, id="half")],
)
@behavior.verdict(default=True)
async def test_temperature_is_accepted(temperature, client, report):
    """Reports whether the endpoint accepts the temperature."""
    response = await client.chat(QUESTION, temperature=temperature)
    report(response.ok)
```

### Read the records of a test's own requests

Most tests need only the response that the client returned. The list
`client.exchanges` holds a record of every request that a test or a fixture
sent in the whole run, in order. The health checks of the plugin are not in
it, and the plugin never empties it. To read your own records, note the
length of the list before you send.

```python
before = len(client.exchanges)
await client.chat(QUESTION)
own = client.exchanges[before:]
```

Do not read the list from the front, and do not count it. What is there
depends on which tests and fixtures ran before.

### Read a parameter of the profile

A test that needs a fact about the model takes the `profile` fixture. This
test builds a prompt that is longer than the context of the model, whatever
that length is:

```python
@behavior.category(default=one_of("rejected"))
async def test_over_length_request(client, profile, report):
    """Reports how the server handles a request over the context limit."""
    prompt = "word " * (profile.max_context_length + 1000)
    response = await client.chat([{"role": "user", "content": prompt}])
    if response.status == 400:
        report("rejected", response.error_message)
    elif response.ok:
        report("accepted")
    else:
        report(f"rejected_{response.status}", response.error_message)
```

Do not use a parameter to decide whether the test runs or what is correct.
A parameter is an input of the request.

### Use random inputs

A test that needs a random input takes it from the `rng` fixture, which is
a `random.Random`. Do not call the functions of the `random` module, and do
not make a generator of your own. A run with the seed of an earlier run then
sends the same inputs.

```python
@behavior.verdict(default=True)
async def test_output_token_limit_is_obeyed(client, rng, report):
    """Reports whether the answer obeys the output token limit."""
    limit = rng.randrange(1, 17)
    response = await client.chat(QUESTION, max_tokens=limit)
    usage = response.usage
    assert usage is not None and usage.completion_tokens is not None
    report(usage.completion_tokens <= limit, f"limit {limit}")
```

The verdict of this test does not depend on the text that the model
samples, because every answer must obey the limit. A test whose result
depends on that text reports a pass rate, with or without random inputs.
See [Report a pass rate](#report-a-pass-rate).

The generator comes from the seed of the run and the id of the test. So a
test gets the same inputs when it runs alone, with other tests or in
another order. `--seed` gives the seed. A run without the flag picks one,
writes it to the run record and prints it in the summary.

The seed fixes the inputs of the tests and not the answers of the model. A
test that wants the endpoint to sample with a seed sends one in its request.

`rng` belongs to one test. A fixture with a wider scope, such as one that
sends a request for a whole class, cannot take it.

## Model profiles

A model profile is one YAML file. It describes one model in one deployment
recipe. It holds the name of the profile, the parameters that tests read,
and any overrides of the defaults that the tests declare.

```yaml
profile: example-model-8xb200
description: Example model on 8xB200 with the production recipe
parameters:
  model: example-org/example-model
  max_context_length: 131072
  max_output_tokens: 32768
baselines:
  chat/prompt_tokens_fixed_prompt:
    expect: pending
    deadline: 2027-01-15
  context/over_length_request:
    expect: {one_of: [rejected]}
  structured_output/json_schema_subset:
    expect: "[0.95, 1]"
  tool_calling/required_tool_response:
    expect: {one_of: [text]}
    reason: This deployment answers in text when a tool call is required.
  vision/image_input_accepted:
    expect: false
    reason: Text-only deployment. The server rejects image parts with a 400.
```

The file follows these rules:

- The file name is the profile name plus `.yaml`. The name has lower case
  letters and digits, with single hyphens, dots or underscores between them.
- The four top-level keys are required, and no other key is allowed.
- `parameters` holds exactly the parameters that the framework defines:
  `model`, `max_context_length` and `max_output_tokens`. The client sends
  `model` as the model name of every request. The other two are whole
  numbers above zero.
- Each key of `baselines` is a test id. Write `baselines: {}` for a profile
  that inherits all defaults, including those of future tests.
- A row has `expect`, and it can have `reason` and `deadline`. Only a row
  with `expect: pending` can have a `deadline`. No other key is allowed.
- A test id that is written twice is an error.

A parameter is an input and not a capability. No parameter says that a model
supports tools or images. The tests run on every profile, and the rows say
what to expect.

### Rows

A missing row inherits the test's current default. An explicit row wins
even if it has the same value as today's default. If the default changes,
only profiles without a row follow it. Delete the row to restore
inheritance. A missing or null `expect` is invalid. A value of `false`
is a valid verdict.

Use the form of `expect` that matches the observation.

- `true` or `false` for a verdict.
- An interval in quotes for a number, such as `"[0.95, 1]"`. The quotes are
  required, because YAML reads `[0.95, 1]` as a list.
- `{one_of: [...]}` or `{none_of: [...]}` for a category. Write a label
  that YAML reads as another type in quotes, such as `"yes"`, `"no"`, `"on"`,
  `"off"`, `"null"` or `"1"`.
- `any`, which accepts every value of the type.
- `pending`, for a value that is not settled. See
  [Pending results](#pending-results).

Give a `reason` when a row expects a value other than the test's default.
A reason is text that is not empty. For example, a text-only deployment
can expect `false` for image input and explain why. The results file
keeps the reason with the observation.

A row without a reason still judges its test with its own value. The
summary names rows that differ from the default and lack a reason in
a line that starts with `note:`. Add the reasons when you see that line.

### Pending results

Give a profile row `expect: pending` while you collect evidence for that
deployment. The test still runs. A valid result counts as pending and
does not count as an established comparison. Other profiles keep their
own rules for that test.

A pending row can have a `deadline`, such as `2027-01-15`. The deadline
includes that whole day in UTC. The plugin uses the run's start date for
every test. A result after the deadline has the outcome `overdue`, which
fails the run.

Pending covers a value that is not settled. It does not cover a test that
gives no value: a pending test that raises still gets status `error`, and
the run fails.

### A run without a profile

A local run can leave the profile out, for an endpoint that has no profile
yet. Pass `--model`. Each result is judged against the default in its
marker. If a test of the run takes the `profile` fixture, also pass
`--max-context-length` and `--max-output-tokens`. A test that `--tests`,
`-k` or `-m` leaves out is not a test of the run. CI and PR runs require
a named profile.

### Maintain baselines

Edit the YAML directly or use the suite binary. A run never edits a
profile. The commands below use the [example suite](example_suite/).
`sync` checks the full collection without filling in inherited rows.
The other commands preview the affected rules, sources and deadlines.
To write the changes, repeat the command with `--apply TOKEN`, using
the token from the preview. If the inputs change, review a new preview.

For `accept`, use a results file from that profile and set `RUN_ID` to
the id in its run record. The example assumes the file is `run.jsonl`.

```bash
suite=//max/tests/integration/test_common/endpoint_behavior/example_suite
./bazelw run "$suite" -- --baseline sync
./bazelw run "$suite" -- --baseline new-profile --profile local-test \
  --description "Local test server" --model my-model \
  --max-context-length 4096 --max-output-tokens 512
./bazelw run "$suite" -- --baseline defer --profile example-model \
  --tests example/chat_answers --deadline 2027-01-31 --reason "Under review."
./bazelw run "$suite" -- --baseline pin --profile example-model \
  --tests example/chat_answers --expect false
./bazelw run "$suite" -- --baseline inherit --profile example-model \
  --tests example/chat_answers
./bazelw run "$suite" -- --baseline accept --profile example-model \
  --tests example/chat_answers --results-file run.jsonl --run-id "$RUN_ID"
```

- `new-profile` defaults to the first profile directory. Use `--directory`
  for a different configured directory. `--defer-all` defers only today's
  collection.
- Repeat `--profile` and `--tests` for bulk edits with `pin`, `inherit`, and
  `defer`. Use exact test IDs. `--expect` takes YAML, so quote numeric
  intervals twice in the shell, for example `--expect '"[25, 25]"'`.
- `accept` requires a finished run for the named profile. A failed comparison
  can supply evidence. A partial run covers only its selected tests. Review
  the recorded rule alongside the current one. A matching rule stays
  unchanged, including a numeric range. A new pin uses the observed
  boolean, a single-label `one_of` rule or an exact numeric interval.
  For example, a mismatch of `0.5` against `[0.8, 1]` suggests `[0.5, 0.5]`.
  For a variable measurement, review repeated observations before using
  `pin` to set a wider interval. Use `--inherit` to remove a pending override
  instead. The command rejects stale evidence if the suite inputs, profile
  parameters, profile description or rule changed. The preview also expires
  when an input changes. Tests can share fixtures, helpers and data, so a
  change to any of these invalidates evidence across the suite.

When migrating an older profile, keep explicit rows, including pins that
equal the default. For each pending marker, add a pending row with its
deadline only to profiles that relied on the marker. Investigate any
other missing rows before they start inheriting defaults.

## What is not allowed

Each of these stops the run at collection, before any request is sent. The
plugin lists every problem in one message.

- A test without exactly one `@behavior.verdict`, `@behavior.number` or
  `@behavior.category` marker. Every test of a session with the plugin is
  a behavior test. Keep ordinary tests in a target without the plugin.
- A module skipped during collection, including by `pytest.importorskip()`.
  The suite cannot establish coverage when the module's tests are missing.
  Profile checks, baseline commands and export also reject the collection.
- A missing or empty test docstring, a default of the wrong form or a
  unit on a nonnumeric test. A unit must be a string. Deferrals and
  deadlines belong in the profile.
- A test that is not `async def`. A sync test that drives the client with
  its own event loop breaks the client for the next test.
- A `@pytest.mark.asyncio` marker with a `loop_scope`, or the older `scope`,
  other than `session`. The client belongs to the session's loop.
- A `@group` marker without a description, or two `@group` markers that
  give one group name two descriptions.
- Two tests with the same id.
- A group name, test name or parameter id with characters outside its set.
- A profile file that breaks one of the rules in
  [Model profiles](#model-profiles), or a `--profile` name that no file has.

Each of these gives the test status `error`, and the run fails. The `error`
of the row is the first line of the reason, cut at 200 characters, because
a reason can hold a text of the endpoint or of an exception. pytest's output
has the whole reason.

- An uncaught exception, in the test or in a fixture. A failed `assert` is
  one. The `location` of the row is the line of the test's file, and the
  whole traceback is in pytest's output.
- `pytest.skip()` or `pytest.xfail()` inside the test, or an xfail marker.
  A skip would remove the test's row. Every test runs on every model, and
  the baseline says what to expect where a model lacks a feature.
- A test that returns without a report or reports twice.
- A value of the wrong type, a nonfinite number or an empty label.
- A task that the test started and did not wait for. The plugin cancels it.
- A profile override of the wrong type for its test. Such a test does not
  run. It gets its error after the health checks, so with an endpoint
  that is down it is `not_run` like every other test.

## Run a suite

A suite runs as one pytest session. The session needs the plugin, pytest in
asyncio auto mode, and one event loop for the whole session, because every
test shares one client.

```bash
python -m pytest path/to/suite \
  -p test_common.endpoint_behavior.plugin \
  --asyncio-mode=auto \
  -o asyncio_default_fixture_loop_scope=session \
  -o asyncio_default_test_loop_scope=session \
  --url http://localhost:8000 \
  --profile example-model-8xb200 \
  --profiles-dir path/to/suite/profiles
```

The session needs pytest-asyncio 0.26 or newer. The plugin stops a session
that lacks one of these settings with a message that names them.

For a run without a profile, replace the last two lines with
`--model my-model`.

The program `suite.py` gives pytest the plugin and these settings, so a
caller gives only the directories of the suite and the arguments of the run:

```bash
python -m test_common.endpoint_behavior.suite \
  --suite-tests path/to/suite/tests \
  --suite-profiles path/to/suite/profiles \
  --url http://localhost:8000 \
  --profile example-model-8xb200
```

A relative directory is relative to the working directory.

The Bazel binary includes the suite's declared `data` and first-party Python
sources in the definition digest. Outside Bazel, the plugin includes Python
files in the test directory. Pass `--suite-input PATH` for each additional
file to both the run and the baseline command.

The program keeps the session apart from the tree above the suite, which
differs between a checkout and a build tree. It gives pytest an empty
configuration file, and it stops the search for `conftest.py` at the
directory of the tests. The root directory of the session alone does
neither. So a suite keeps its `conftest.py` in the directory of its tests,
and a setting that a suite needs goes into the arguments.

A suite in this repository runs through a Bazel binary that starts this
program. See [Build targets for a suite](#build-targets-for-a-suite).

The following table lists the plugin's flags.

| Flag                      | Meaning                                                         | Default                                       |
|---------------------------|-----------------------------------------------------------------|-----------------------------------------------|
| `--url URL`               | The root URL of the endpoint, with or without `/v1`             | Required                                      |
| `--profile NAME`          | The model profile of the run                                    | No profile                                    |
| `--profiles-dir DIR`      | A directory that holds profile files. Repeat the flag for more. | Required with `--profile`                     |
| `--model NAME`            | The model name that every request carries, without a profile    | Required without `--profile`                  |
| `--max-context-length N`  | The parameter of that name, without a profile                   | Required if a test of the run takes `profile` |
| `--max-output-tokens N`   | The parameter of that name, without a profile                   | Required if a test of the run takes `profile` |
| `--tests ID_OR_GROUP`     | Run only this test id or group. Repeat the flag for more.       | Every test                                    |
| `--seed N`                | The seed of the random inputs from `rng`, from 0 to 4294967295  | The run picks one and records it              |
| `--results-file PATH`     | Where to write the results                                      | `endpoint_behavior_results.jsonl`             |
| `--recovery-wait SECONDS` | How long to wait for the endpoint after a failed health check   | 60                                            |
| `--run-id ID`             | A unique identifier for the run and every row                   | A new UUID                                    |
| `--run-source SOURCE`     | `local`, `ci` or `pr`. The last two require a profile.          | `local`                                       |
| `--suite-revision REV`    | The revision of the tests and profiles                          | Unknown                                       |
| `--server-revision REV`   | The revision of the server                                      | Unknown                                       |
| `--deployment TEXT`       | The deployment recipe without secrets                           | Unknown                                       |
| `--ci-url URL`            | The link to the CI run                                          | Unknown                                       |
| `--clean` or `--dirty`    | Whether the suite has uncommitted changes                       | Unknown                                       |

The id of a parametrized test without its parameter selects every
parameter: `--tests sampling/temperature_is_accepted`.

A profile gives the model name and the parameters, so `--model` and the two
parameter flags cannot go with `--profile`. The plugin looks for
`NAME.yaml` in every profile directory, and exactly one directory must have
it.

If the endpoint needs an API key, set the environment variable
`ENDPOINT_API_KEY`. There is no flag for it, because a flag shows in the
process list and in logs. Keep credentials, query strings and fragments
out of both `--url` and `--ci-url`.

The following table lists the exit codes.

| Code | Meaning                                                                   |
|------|---------------------------------------------------------------------------|
| 0    | Pass: every outcome is `match`, `pending` or `observe_only`               |
| 1    | Fail: a result does not match or is overdue, or a test has status `error` |
| 10   | Incomplete: no result failed, and some tests did not run                  |
| 4    | A usage error, such as a test that breaks a collection rule               |
| 3    | An internal error in pytest or a plugin                                   |
| 2    | pytest was interrupted or a module failed or skipped during collection    |
| 5    | No test ran: the files hold none, or a filter fits none                   |

For a required gate, block on every nonzero exit. The summary shows
execution and established comparisons separately. A run with only
pending or unrestricted expectations can pass with zero comparisons.
Use `-v` to see each observation, its default, its effective rule and
the source of that rule. Use `-q` for the counts and results path.

Code 4 is the code of a usage error in pytest. The program of a suite gives
the same code when its arguments or the directories of the suite are not
usable.

### Build targets for a suite

The macro `endpoint_behavior_suite` in `suite.bzl` makes the build targets
of a suite. With every default, a suite is one package with this layout and
one call of the macro:

```text
<suite>/
  BUILD.bazel
  tests/               the behavior tests, and a conftest.py if there is one
  profiles/            the profile files
  internal/profiles/   the profile files of private models
```

```python
load(
    "//max/tests/integration/test_common/endpoint_behavior:suite.bzl",
    "endpoint_behavior_suite",
)

endpoint_behavior_suite(name="my_suite")
```

`example_suite/` in this directory is such a suite, with one test and one
profile. Copy its `tests/`, its `profiles/` and the first call in its build
file to start a new suite. The second call and the `more/` directory are
there to test the parameters of the macro.

Run the suite against an endpoint with `bazel run`. The arguments after `--`
go to pytest and the plugin. Use [`--baseline`](#maintain-baselines) for
profile maintenance.

```bash
./bazelw run //path/to/suite:my_suite -- \
  --url http://localhost:8000 \
  --profile example-model-8xb200
```

The following table lists the parameters of the macro. Only `name` is
required.

| Parameter       | Meaning                                                                 | Default                             |
|-----------------|-------------------------------------------------------------------------|-------------------------------------|
| `name`          | The name of the binary                                                  | Required                            |
| `tests_dir`     | The directory of the test files, relative to the package                | `"tests"`                           |
| `profiles_dirs` | The directories of the profile files, relative to the package           | `["profiles", "internal/profiles"]` |
| `deps`          | What the tests import, apart from the framework, the client and pytest  | `[]`                                |
| `data`          | Files the tests read and the binary fingerprints for evidence           | `[]`                                |
| `args`          | Extra pytest arguments for runs and `--check`, omitted for `--baseline` | `[]`                                |
| `profile_check` | Whether to make the check of the profile files                          | `True`                              |
| `run_check`     | Whether to make the check that starts the binary                        | `True`                              |
| `tags`          | Tags for every target                                                   | `[]`                                |
| `visibility`    | The visibility of the binary                                            | The default of the package          |

A directory of `profiles_dirs` can be absent. The public tree does not have
`internal/profiles/`, and the default names it for that reason.

The binary fingerprints the suite's transitive first-party Python sources,
including the endpoint client, and every file listed in `data`. Declare
prompts, images and other inputs even when they live under `tests_dir`.
An undeclared data file cannot invalidate an observation or preview.

The macro makes these targets:

- `<name>`: the binary that runs the suite in one pytest session. It has
  the profile files in its `data`. The macro writes its program, which
  holds the directories of the suite and the `args`, so the binary needs no
  argument to find them.
- `<name>.tests`: a library that holds every Python file below `tests_dir`,
  and the files of the `data` parameter. A file that a test reads needs an
  entry in `data`, also when it is beside the test. The macro does not
  take every file of the directory, because that would include a file that
  is not in the repository, such as an editor's swap file.
- `<name>.profiles`: the profile files.
- `<name>.program`: the rule that writes `<name>_main.py`, the program of
  the binary, into the package. A suite must not have a file of that name
  in its package. Bazel gives no error for it: the name then means the
  written program, and the file of the suite is not used.
- `<name>.profile_check` and `<name>.run_check`: the two presubmit checks.
  See [Check a suite in presubmit](#check-a-suite-in-presubmit).

The test files are a library and not a `modular_py_test`. That macro makes
one test target for each test file, so each file would run in a session of
its own and write a results file that looks complete. Do not split the
tests of a suite into shards or into more than one session for the same
reason.

The run is a binary and not a test for these reasons:

- A run needs an endpoint, so it must not be in presubmit.
- Bazel keeps the result of a test that passed. A second run against the
  endpoint would then send no request.
- `bazel test` has one exit code for every failed test. After a build that
  succeeds, `bazel run` returns the exit code of the program, so a caller
  can tell an incomplete run from a failed one.

A build that fails also ends `bazel run` with exit code 1, which is the code
of a failed run. A caller that acts on the exit code takes two steps:

1. Build the binary with `bazel build`, and stop if that build fails.
2. Start the run with `bazel run`. It finds the binary built, so its exit
   code is the code of the program.

The second step is `bazel run` and not the built file under `bazel-bin`.
This repository builds no runfiles directory with `bazel build`, so the
built file cannot start until `bazel run` has made that directory.

The results file does not show a build that failed: the run wrote no file,
and the file of an earlier run in the same directory is still there. The
default name of the results file is in `.gitignore`.

A run with `bazel run` starts in the runfiles directory of the binary, and
Bazel gives the directory of the caller in `BUILD_WORKING_DIRECTORY`. The
program reads a relative `--results-file` or `--profiles-dir` of the caller
from that directory, and gives pytest the absolute path. It does not change
to that directory: pytest prints the path of each test file from the
directory in which it started, and from the directory of the caller that
path goes through Bazel's output tree.

### A suite without the macro

The macro is one way to use the framework, and each part below it works
alone:

- The plugin needs only pytest and the settings in the command at the start
  of this section. It does not know the program or the macro. The
  framework's own tests run each specimen suite in this way.
- The program `suite.py` needs only the directories of a suite, as
  absolute paths or as paths from the working directory.
- The checks are functions. `check_suite` in `consistency.py` takes what
  pytest gets to collect the tests, and the directories of the profiles.
  `check_profiles` and `check_run` in `suite_check.py` take a `Suite`, which
  `locate` in `suite.py` makes from the directories.

A suite whose layout the macro does not fit writes its own targets. Its
tests or its profile files can be in another package, for example. Such
targets must do the following:

- Run all the test files in one session, with the plugin flag, the three
  asyncio arguments and `--profiles-dir` for each directory of profiles. A
  session that runs only some of the files writes a results file that looks
  complete, unless a profile has a row for a test in the files that were
  left out. Then the run is marked partial. A profile that inherits every
  default has no rows to reveal omitted files.
- Have the profile files in the `data` of the target that runs the suite.
- Depend on `//max/tests/integration/test_common/endpoint_behavior`.
- Run each check with the files of the target that runs the suite. A check
  that lists the profile files in its own `data` passes for a binary that
  lost them.

## Read the results file

The results file is JSON Lines. The binary of a suite writes it to the
directory in which the caller ran the command. In a Bazel test it goes to
the test's undeclared outputs directory. The field `record` says what each
line is:

1. The first line is the `run` record.
2. Each test adds one `result` line when it ends. A test that did not run
   gets its line at the end of the session, before the conclusion.
3. The last line is the `conclusion`.

A file without a conclusion can help diagnose an interrupted run. It
cannot establish a pass or supply evidence for `accept`.

A run that stops at collection writes no file at all. That is the case for
a usage error, for a test file that fails to import, for files that hold no
test and for a filter that fits no test. Such a run also leaves the file of
an earlier run at the same path as it is, so read the exit code first.

Use a fresh path and run id for each invocation. For a required full run,
first check that the process exited with 0. Then call
`completed_run(path, run_id, profile, full=True)` in `results.py` to verify
the version, identity, selection, row counts and passing conclusion.
Run the whole suite through its binary so the selection covers all files.

The `run` record holds what the run was asked to do. The fields that need an
explanation are these:

- `run_id` identifies the run and appears on every record.
- `selected_count` counts the selected tests. `total_count` counts the
  collected tests before filtering, or is `null` when an early filter or a
  profile row without a collected test leaves the total unknown.
- `source`, `suite_revision`, `server_revision`, `dirty`, `deployment` and
  `ci_url` record the context supplied by the caller.
- `profile_description` records the description from the named profile.
- `profile`: the name of the model profile, or `null` for a run that was
  judged against the defaults.
- `parameters`: the parameters of the profile. In a run without a profile
  these are the values of the flags, with `null` for a flag that was not
  given.
- `seed`: the seed of the random inputs. Give it to `--seed` to send the
  same inputs again.
- `selection`: the names given to `--tests`.
- `arguments`: the files and node ids that pytest was given. One inside
  pytest's root directory is written relative to it. One outside it is
  recorded as given.
- `keyword_filter` and `marker_filter`: the expressions of `-k` and `-m`.
- `partial`: `true` when the run left tests out. A filter, a node id or a
  plugin that drops tests sets it. So does a profile that has a row without
  a test in the files that pytest collected. The summary names such rows in
  a line that starts with `partial:`. Either the run was given only some
  files of the suite, or the test of the row no longer exists. The row of a
  test that a filter left out is not in that line. A node id, `--ignore`,
  `--ignore-glob` or a discovery override can hide files before collection.
  In that case the total is unknown and the run omits this line. The
  conclusion of a partial run covers only the tests that ran. Checks and
  exports reject filters, including those from `PYTEST_ADDOPTS`.
- `groups`: the description of each group, or `null` for a group without a
  marker.

The record also has `url`, `model`, `started_at` and `version`. The version
is 2.

The following table lists the fields of a `result` line.

| Field             | Meaning                                                                                                      |
|-------------------|--------------------------------------------------------------------------------------------------------------|
| `run_id`          | The id of the run                                                                                            |
| `test_id`         | The id of the test                                                                                           |
| `test_location`   | The file and line of the test                                                                                |
| `definition`      | A digest of the suite's Python sources and declared data that lets `accept` detect edits since the run       |
| `group`           | The group name                                                                                               |
| `description`     | The first paragraph of the test's docstring                                                                  |
| `result_type`     | `verdict`, `number` or `category`                                                                            |
| `value`           | The reported value, or `null` unless the status is `ok`                                                      |
| `unit`            | The unit of a number, if the test gave one                                                                   |
| `message`         | The note that the test gave with its result                                                                  |
| `status`          | `ok`, `error` or `not_run`                                                                                   |
| `error`           | Why a test with status `error` failed: the first line of the reason, cut at 200 characters                   |
| `phase`           | Where it failed: `setup`, `call`, `teardown` or `health_check`                                               |
| `location`        | For an exception, the last line of the test's file that it passed, as `file:line`. `null` if it passed none. |
| `outcome`         | `match`, `mismatch`, `observe_only`, `error`, `pending`, `overdue` or `not_run`                              |
| `direction`       | `below` or `above` for a number outside its interval                                                         |
| `baseline`        | The effective rule, including `pending` or `any`. An incompatible override leaves it `null`.                 |
| `baseline_source` | `profile` for an explicit row, even if it equals the default, or `default` for inheritance                   |
| `rule_location`   | The profile file and test id for a row, or the test location for a default                                   |
| `default`         | The default from the test's marker, also recorded when the profile overrides it                              |
| `reason`          | The reason on the profile's row, if it has one                                                               |
| `deadline`        | The deadline of a pending result, if it has one                                                              |
| `duration_s`      | How long the test body ran. `null` for a test that did not reach its body.                                   |
| `position`        | The place of the test among those that started, from 1. `null` for a test with status `not_run`.             |

The `conclusion` record has `run_id`, `conclusion`, `exit_code`, `execution`
with counts by status, `counts` with counts by outcome, and `finished_at`.
The terminal summary uses the same counts. Only `match` and `mismatch`
count as established comparisons.

- The run fails if any outcome is `mismatch`, `error` or `overdue`.
- It is incomplete if no outcome failed and at least one is `not_run`.
- It passes if every outcome is `match`, `pending` or `observe_only`.

A results file always has at least one row, because a session in which no
test is left writes no file and exits with 5. The gate gives an empty set of
outcomes the conclusion incomplete, because a run without a result checked
nothing.

## Check a suite in presubmit

The macro creates two CPU test targets for one revision. A separate
[PR check](#review-baseline-changes) compares revisions. All three run
without a live endpoint.

| Target                 | What it does                                                          | It fails for                                                                                                         |
|------------------------|-----------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------|
| `<name>.profile_check` | Collects the tests, reads every profile file and compares them        | A row without a test, a row of the wrong form, a file that a run would refuse                                        |
| `<name>.run_check`     | Starts a run with one profile against a port that refuses connections | A program that does not start the session, a profile file that the binary does not get, a relative path that is lost |

No test sends a request in the run of the second check. Each test gets a
row with status `not_run`, and the exit code is 10. The check starts two
runs, whatever the number of profiles: one with a profile of the suite, and
one with a copy of that profile in a relative directory of the caller.

Both checks run the binary itself, so they read the files that the binary
has. Each check collects the tests with the arguments that keep a run apart
from the tree above the suite, so it sees the tests as a run does. A change
to a test file or a profile file changes an input of both targets, so
presubmit runs them for that change.

Run the checks of a suite with this command:

```bash
./bazelw test //path/to/suite:all
```

Turn a check off with `profile_check = False` or `run_check = False`. A
suite without a profile needs both off, because each check refuses a suite
that has none. A test without a row inherits its default and passes the
profile check. A row without a test fails the check.

No check runs the bodies of the behavior tests. Only a run against an
endpoint does that.

### Review baseline changes

The two checks validate one revision. To see what a change does to
existing profiles, compare the resolved rules from both revisions.
For example, removing a pin equal to the default leaves the accepted
value unchanged today. The profile will follow the next default change.

The Endpoint behavior impact workflow
(`.github/workflows/endpointBehaviorImpact.yaml`) runs
`ci/accuracy_eval/endpoint_impact.sh` in the internal repository.
It compares GitHub's prospective merge with its first parent, the base.
New workflow runs cancel older ones for the same PR.

The workflow checks every PR. Changes under `max/tests` or to the workflow
or script start the build container. The script queries Bazel on both
revisions because a suite can use helpers or data from another package,
and a PR can remove a dependency or an entire suite.
If you add inputs outside `max/tests`, include those paths in the workflow
filter too.

A change confined to an unrelated package under `max/tests` still incurs
checkout and query costs. It skips the exports and produces no impact
artifact. Before making this check mandatory, the workflow needs a cheaper
dependency lookup that lets unrelated PRs skip the container.

A change to a suite, its dependencies, the framework or the comparison
code triggers `--check=export` for **all suites** on each revision.
Each revision uses its own code. The job summary shows counts. The
`endpoint-impact-<base>-<merge>` artifact contains `impact.txt` with
additions, removals, changes to rules, sources and deadlines, and the
number of established comparisons gained or lost.

Check the affected profiles and explain any change to established
expectations or loss of coverage in the PR.
The same review applies to a hand edit and a command edit. Ask the code
owners to review changes to defaults even when no profile file changes.
A live run uses only its current rules and never reads the comparison report.

To reproduce the comparison locally, use disposable Git worktrees named
`base` and `merge` in a fresh directory. Check out the prospective merge
in `merge` and its first parent in `base`. Run these commands from their
parent directory in the internal repository's development environment.
The script may install an export adapter in the disposable base worktree.

```bash
script=merge/ci/accuracy_eval/endpoint_impact.sh
bash "$script" --check-paths
```

If the script prints `affected=true`, reproduce the export and comparison
from the same directory. The script creates a fresh `review/` directory.

```bash
bash "$script" "$(git -C base rev-parse HEAD)" "$(git -C merge rev-parse HEAD)"
cat review/impact.txt
```

### Call the check from a test of your own

`check_suite` in `consistency.py` is the function behind the profile check.
It collects the tests of the suite with pytest and the plugin, reads every
profile file, and compares them.

A suite without the macro can call `check_suite` from one ordinary test.
The test is in a directory beside the behavior tests and not above them:

```text
<suite>/
  tests/      the behavior tests
  profiles/   the profile files
  check/      test_profile_files.py, with its own BUILD.bazel
```

```python
from pathlib import Path

from test_common.endpoint_behavior.consistency import check_suite

SUITE = Path(__file__).parent.parent


def test_profile_files_fit_the_tests() -> None:
    check = check_suite(
        [str(SUITE / "tests")],
        [SUITE / "profiles", SUITE / "internal" / "profiles"],
    )
    print(check.report())
    assert not check.problems
```

The directories matter because `modular_py_test` gives pytest the directory
of the target's package, and pytest collects every test file below it. The
session of the check does not load the plugin:

- With the check above `tests/`, that session also collects the behavior
  tests, and each one fails with `fixture 'client' not found`.
- With the check among the behavior tests, the collection that `check_suite`
  starts also collects the check, and raises a `CollectionError`.

The target of the check must do the following:

- Depend on the library that holds the suite's test files, and name it in
  `ignore_extra_deps`, because the check imports none of them. The library
  brings the test files and the libraries that they import. Without the
  test files, `check_suite` raises a `CollectionError`.
- Have the target that runs the suite in its `data`, and not the profile
  files. That target brings the profile files that are in its own `data`.
  If it loses them, the check fails with
  `The profile directories hold no profile`. With the files in the `data`
  of the check, a target without them would pass.
- Depend on `//max/tests/integration/test_common/endpoint_behavior`.

If the suite has a `conftest.py`, keep it in `tests/`. The collection that
`check_suite` starts loads it there. A `conftest.py` in the suite's top
directory is also loaded by the session of the check, which has no plugin.

A change to a test file or a profile file then changes an input of the
target, so presubmit runs the check for that change.

Give `check_suite` the whole suite. With only some of its files, the rows
of the other tests look like rows without a test. The first list goes to
pytest, so it can also hold an option that the collection needs. If the
suite runs through `suite.py`, add the arguments from `isolation_arguments`
in `suite.py` to that list, so that the check collects the tests as the run
does.

A directory that does not exist holds no profile, so a suite can name an
internal directory that the public tree does not have. The check fails only
when no directory holds a profile.

This route is the only one today for a suite whose profiles are all
internal, because the macro cannot make its checks only in the internal
tree. If every profile of a suite is internal, keep the check and its target
internal too, in `<suite>/internal/check/`. In the public tree the check
would have nothing to read, and it would fail. The test is then one
directory deeper, and it names one directory of profiles:

```python
SUITE = Path(__file__).parent.parent.parent


def test_profile_files_fit_the_tests() -> None:
    check = check_suite(
        [str(SUITE / "tests")], [SUITE / "internal" / "profiles"]
    )
    print(check.report())
    assert not check.problems
```

The following table lists the problems, which fail the check.

| Problem                                                                                      | Fix                                                                                                 |
|----------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| `the profile ... has a row for this id, and no test has it`                                  | Remove the stale row. Review the inherited default for any new id.                                  |
| `the row of this test in the profile ... is not a number baseline` (or verdict, or category) | Write the row's `expect` in the form of the test's result type                                      |
| `The profile file ... breaks these rules` or `... cannot be read`                            | Fix the file. See [Model profiles](#model-profiles).                                                |
| `The profile ... has more than one file`                                                     | Keep one of the files                                                                               |
| `The profile directories hold no profile`                                                    | Pass the directories that hold the profile files, and have the target that runs the suite in `data` |

The check also writes notes. A note does not fail the check:

- A pending result after its deadline. A run with that profile fails on it,
  but this check does not. A check that fails on a date blocks changes that
  did not cause it, and its result does not fit the build cache.
- A row that differs from the default of its test and has no reason.

Presubmit shows the notes to nobody. The test prints them, and Bazel shows
the output of a passing test only on request. To read them, run the target
of the check yourself:

```bash
./bazelw test <target of the check> --test_output=all --nocache_test_results
```

A run with a profile reports an expired deadline as an `overdue` outcome
and a missing reason in a `note:` line of its summary.

`check_suite` raises a `CollectionError` with pytest's output when pytest
cannot collect the tests, for example when a test breaks a rule of
[What is not allowed](#what-is-not-allowed).

## Messages and fixes

The first table lists the messages that stop a run before it starts. A
message about one test starts with the pytest node id of the test, under the
line `These tests cannot run as endpoint behavior tests:`. A message about a
flag, a setting or a profile file names no test.

| Message                                                                        | Fix                                                                                                                    |
|--------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------|
| `it has no @behavior marker`                                                   | Add a typed behavior marker, or move the test to a target without the plugin                                           |
| `it has no description in its docstring`                                       | Describe the observation in the first paragraph of the test docstring                                                  |
| `declare exactly one behavior`                                                 | Keep one typed marker per test                                                                                         |
| `its result type ... is not a ResultType`                                      | Use `@behavior.verdict`, `@behavior.number` or `@behavior.category`                                                    |
| `its default is not a verdict` (or number, or category)                        | Write the default in the form of the result type                                                                       |
| `it is not an async def`                                                       | Make the test `async def` and await the client                                                                         |
| `its asyncio marker asks for the ... loop`                                     | Remove `loop_scope` from the marker, or remove the marker                                                              |
| `its group has no description`                                                 | Give the `@group` marker a description                                                                                 |
| `its group ... has another description at ...`                                 | Use one description for one group name                                                                                 |
| `its group name ... has characters other than ...`                             | Pass a `name` with lower case letters, digits and underscores                                                          |
| `its name ... has characters other than ...`                                   | Rename the test function                                                                                               |
| `its parameter id ... has characters other than ...`                           | Give the parameter an id with `pytest.param(..., id="...")`                                                            |
| `its id ... is also the id of ...`                                             | Rename one test, or put it in another group                                                                            |
| `--tests names no test id and no group`                                        | Build the id from the group name and the function name. `--collect-only` lists pytest's node ids and not the test ids. |
| `unexpected marker arguments, use pending only in a profile`                   | Move the deferral and any deadline to the profile row                                                                  |
| `a unit must be a string on a number`                                          | Pass a string as `unit` to `@behavior.number`                                                                          |
| `the row has a deadline, and only a pending row has one`                       | Remove the deadline or set `expect: pending`                                                                           |
| `the deadline ... is not a date such as 2027-01-15`                            | Write the deadline as `YYYY-MM-DD`                                                                                     |
| `A run id cannot be empty`                                                     | Supply a unique `--run-id` or omit the flag to generate one                                                            |
| `--profile is required for CI and PR runs`                                     | Pass `--profile` when using `--run-source ci` or `--run-source pr`                                                     |
| `Supply a URL without credentials, query or fragment`                          | Use plain endpoint and CI URLs. Set `ENDPOINT_API_KEY` for authentication.                                             |
| `--url is required`                                                            | Pass the flag                                                                                                          |
| `--model or --profile is required`                                             | Name a profile, or pass `--model` for a run without one                                                                |
| `--profile needs --profiles-dir`                                               | Pass the directory that holds the profile files                                                                        |
| `... cannot go with --profile`                                                 | Remove the flag. The profile gives the model name and the parameters.                                                  |
| `No profile has the name ...`                                                  | Use one of the names that the message lists, or add the profile file                                                   |
| `The profile ... has more than one file`                                       | Keep one of the files                                                                                                  |
| `The profile file ... breaks these rules`                                      | Fix each rule that the message lists. See [Model profiles](#model-profiles).                                           |
| `The profile file ... cannot be read`                                          | Fix the YAML. A key that is written twice is one cause.                                                                |
| `The profile file ... is not a mapping with the keys ...`                      | Write the four keys at the top level. An empty file is one cause.                                                      |
| `... or --profile is required, because these tests read the profile fixture`   | Name a profile, or pass the parameter flags                                                                            |
| `pytest-asyncio is not active`                                                 | Do not pass `-p no:asyncio`, and install pytest-asyncio 0.26 or newer                                                  |
| `... is not a known setting`                                                   | Raise pytest-asyncio to 0.26 or newer                                                                                  |
| `... is ... and not 'session'`                                                 | Pass both `-o asyncio_default_..._loop_scope=session` arguments                                                        |
| `The asyncio mode is not auto`                                                 | Pass `--asyncio-mode=auto`                                                                                             |
| `--seed is ... and not from 0 to 4294967295`                                   | Pass a seed in that range                                                                                              |
| `the parameter ... is ... and not a whole number above zero` (or `not a name`) | Fix the value of the parameter flag                                                                                    |
| `A test file failed to import, so there is no complete run to record`          | Fix the import, and do not pass `--continue-on-collection-errors`                                                      |

The second table lists what the `error` field of a row can hold.

| Error                                                                                                                          | Cause and fix                                                                               |
|--------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| The text of an exception                                                                                                       | Check the traceback for a test, fixture or endpoint failure. Let endpoint errors propagate. |
| `pytest.skip and pytest.xfail are not allowed`                                                                                 | Remove the skip or xfail. Let the test run and report.                                      |
| `[XPASS(strict)]`                                                                                                              | The test passed with an xfail marker. Remove the marker.                                    |
| `the test returned without a report`                                                                                           | Call `report()` once on every path that produces an observation                             |
| `the test reported 2 results`                                                                                                  | Call `report` exactly once                                                                  |
| `a number is an int or a float`, `a number is finite`, `a verdict is True or False`, `a category is a label that is not empty` | Report a value that the type allows                                                         |
| `the test left 1 task(s) running`                                                                                              | Await every task that the test starts, or cancel it                                         |
| `the endpoint failed the health check after the test`                                                                          | The endpoint went down during or after this test. Look at the endpoint's logs.              |
| `the row of this test in the profile ... is not a number baseline` (or verdict, or category)                                   | Write the row's `expect` in the form of the test's result type.                             |
| `the endpoint behavior plugin failed`                                                                                          | A fault in the plugin. The test may be correct. Report it to the owners of this directory.  |

A mismatch is not an error: its row has status `ok` and the outcome
`mismatch`. pytest shows the test as failed with the text `the result ...
does not match the baseline ...`, and with `(below)` or `(above)` for a
number.

An overdue result is not an error either: its row has status `ok` and the
outcome `overdue`. pytest shows the test as failed with the text `the result
... is pending, and its deadline ... has passed`. Review the evidence and
pin a value, restore inheritance or extend the deadline with a reason.

A row with status `not_run` has no error. The summary at the end of pytest's
output says why the run stopped: the endpoint failed the health check before
the first test, or it did not recover after a failed check. If pytest
stopped the run itself, for example with `-x`, the summary has no `stopped:`
line.

## What the client returns and raises

A test reads a response to report a value, so a response that says the
endpoint failed must not reach the test as a value. The client decides
which is which:

- It returns a response when the request itself can cause the status: a
  200, or a 4xx such as 400, 404, 413 or 422.
- It raises an `EndpointError` for everything else: a 5xx status, a 401,
  403, 408 or 429 status, a request that passes its time limit, a
  connection that fails, a stream that has an error event or ends without
  the `[DONE]` marker, and a status 200 whose body is an error.

The docstring of `EndpointClient` in `../endpoint_client/client.py` is the
full reference.

## Change the framework

The plugin's own tests are in `test_plugin.py`, the gate's are in
`test_gate.py`, the tests for profile files are in `test_profiles.py`, the
tests for the presubmit check are in `test_consistency.py`, the tests for
the repeat loop are in `test_attempts.py`, and the tests for the program of
a suite are in `test_suite.py`. The checks of `example_suite/` exercise the
macro with default and custom directories. Its `baseline_sync` target also
checks that the packaged binary accepts `--baseline=sync` when the suite
has pytest-only arguments. Run the framework and example tests together.

```bash
./bazelw test //max/tests/integration/test_common/endpoint_behavior/...
```

The client and its stub server have their own tests in
`../endpoint_client/`, which that command does not run:

```bash
./bazelw test //max/tests/integration/test_common/endpoint_client/...
```

The plugin's tests do not use the plugin to judge themselves. They work as
follows:

- A specimen suite in `specimens/` is written with the plugin, like a real
  suite. Its files are named `specimen_*.py`, so pytest does not collect
  them with the framework's tests.
- Each specimen test declares the row that it must produce with
  `@expect_row`.
- `test_plugin.py` runs each specimen suite in its own pytest session
  against a stub server, and compares the results file, the exit code and
  the output with the declarations.

To change what the plugin does for a test, add a specimen test with its
`@expect_row` to `specimens/specimen_rows.py`. To add a collection rule,
add a case to `COLLECTION_PROBLEMS` in `test_plugin.py`.

`specimens/specimen_profile.py` is the suite that runs with a profile. Its
`PROFILE` constant is the profile file, so each row sits in the same file as
the test that it judges. To change how a row is judged, add a test and its
row there. To add a rule for the profile file itself, add a case to
`BROKEN_RULES` in `test_profiles.py`.

The rules live in two modules that do not import pytest, so that a command
that runs no test can use them. `gate.py` judges a result against a
baseline. `profiles.py` reads a profile file and finds the baseline of a
test. To add a parameter, add a `str` or `int` field to `Parameters` in
`profiles.py`: the flag and the check of the profile file follow from the
field. A field of another type also needs its own check in
`parameter_problem`, which raises a `TypeError` until it has one.

`suite.py` is the program of a run and imports nothing that imports the
plugin, because pytest must import the plugin itself. For that reason it
starts `suite_check.py`, `baseline.py` or `export.py` in a separate process.

`baseline.py` handles the profile commands. It uses the same resolved
rules as `export.py`, which writes a snapshot for one suite and revision.
`impact.py` compares two sets of snapshots by suite, profile and test id.
It checks the revisions and targets before comparing them. See
`test_suite.py` for the command tests and `test_impact.py` for the
comparison tests. In the internal repository, run
`./bazelw test //ci/accuracy_eval:test_endpoint_impact` to check how
the workflow handles shared inputs, unrelated packages and suite removal.

`consistency.py` is the check of the profile files. It gets the tests of a
suite from `collect_tests` in `plugin.py`, which runs pytest's collection
with the plugin and runs no test. So the check sees the tests as a run
does, with the same collection rules. `check_profile` holds the rules for
one profile and touches no file.

The stub server cannot know the order of the requests, because another
process sends them. A specimen test names the answer that it wants in its
message, and `specimens/endpoint_script.py` picks the reply from that.

## Not built yet

Do not rely on these. Each one is planned and has no code:

- A suite whose profiles are all internal. With the checks on, both fail
  in the public tree, which has no profile. With them off, the internal
  tree has no check. The macro cannot make the checks only where the
  internal directory exists.
- A random generator for a fixture with a wider scope than one test.
- Tags on a group.
- A rule for `pytest.mark.skip` and `pytest.mark.skipif`. Today such a test
  gets status `error`.
- A saved copy of the exchanges of a failed row.
