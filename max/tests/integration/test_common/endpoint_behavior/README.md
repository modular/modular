# Endpoint behavior tests

This directory holds the framework for endpoint behavior tests: tests that
send requests to an OpenAI-compatible endpoint and record what it does. The
framework is a pytest plugin. It gives every test exactly one row in a
results file and judges each row against a baseline.

Read this page before you write a behavior test or change the plugin. When
you change what the plugin does, change this page in the same commit.

## How a run works

A run is one pytest session with the plugin loaded. It has these steps:

1. The plugin checks the session settings and every collected test. A test
   that breaks a rule stops the run before any request is sent.
2. The plugin sends one health check to the endpoint. If it fails, no test
   runs.
3. Each test runs, reports one result, and gets one row in the results file.
   After each test the plugin sends another health check.
4. The plugin judges each result against its baseline and writes the
   conclusion of the run: pass, fail or incomplete.

A test observes and the baseline judges. A test never decides whether its
own result is correct for one model.

## Write a test

A behavior test is an `async def` pytest function with the `@behavior_test`
marker. It takes the `report` fixture and reports exactly one result.

```python
from test_common.endpoint_behavior.gate import ResultType
from test_common.endpoint_behavior.markers import behavior_test, group
from test_common.endpoint_behavior.plugin import Report
from test_common.endpoint_client.client import EndpointClient

QUESTION = [{"role": "user", "content": "What is the weather in Paris?"}]


@group(description="Tool calling through the chat completions API")
class TestToolCalling:
    @behavior_test(
        description="tool_choice=required produces a tool call",
        result=ResultType.VERDICT,
        default=True,
    )
    async def test_required_produces_call(
        self, client: EndpointClient, report: Report
    ) -> None:
        response = await client.chat(
            QUESTION, tools=[WEATHER_TOOL], tool_choice="required"
        )
        report.verdict(
            bool(response.tool_calls), "no tool call in the response"
        )
```

The file `specimens/specimen_pass.py` is a small suite that the framework's
own tests run, so it always works with the current plugin.

### The marker

`@behavior_test` takes three arguments, and all are required:

- `description`: what the test observes, in one sentence.
- `result`: the result type, as a member of `ResultType`.
- `default`: the baseline that judges the result. Its form depends on the
  result type.

### Result types and baselines

The following table lists the three result types.

| Result type           | Report with                         | Baseline form             | Matches when            |
|-----------------------|-------------------------------------|---------------------------|-------------------------|
| `ResultType.VERDICT`  | `report.verdict(value)`             | `True` or `False`         | The values are equal    |
| `ResultType.NUMBER`   | `report.number(value, unit="...")`  | An interval as a string   | The value is inside     |
| `ResultType.CATEGORY` | `report.category(label)`            | `{"one_of": ["a", "b"]}`  | The label is in the set |

Choose the type from what the test can observe:

- Use a verdict when there are two outcomes, such as "the response has a
  tool call."
- Use a number for a count, a measurement or a pass rate. A pass rate is a
  number from 0 to 1.
- Use a category when there are several named outcomes, such as a request
  that the server may reject, truncate or accept.

A number baseline is an interval in the standard notation, written as a
string. A square bracket includes the end and a round bracket excludes it.

| Baseline       | Meaning                               |
|----------------|---------------------------------------|
| `"[0.95, 1]"`  | From 0.95 to 1, with both ends        |
| `"[41, 41]"`   | Exactly 41                            |
| `"(0, 1]"`     | Above 0 and up to 1, with 1           |
| `"[0, 200)"`   | From 0 up to 200, with 0, without 200 |
| `"[100, inf)"` | 100 or more                           |

Both ends are limits. A value above the upper end does not match, so
`"[0.95, 1]"` fits a pass rate and not a count or a time.

The baseline `"any"` accepts every value of the type. Use it for a result
that you record and do not gate on.

Each `report` method takes an optional message as its second argument. The
message is a note for the person who reads the result, such as the counts
behind a pass rate. It is recorded as text, so you can pass an exception.

### Groups and test ids

A test class or a test module is a group. The `@group` marker describes it:
put it on a class, or assign it to `pytestmark` in a module.

The group name comes from the first of these that applies:

1. The `name` argument of the marker.
2. The class name without `Test`, in snake case: `TestToolCalling` gives
   `tool_calling`.
3. The file name without `test_`: `test_chat.py` gives `chat`.

A test id is the group name, a slash, and the function name without
`test_`, such as `tool_calling/required_produces_call`. The id does not hold
the file path, so you can move a file without changing ids. A parametrized
test has one id for each parameter, such as
`sampling/temperature_is_accepted[zero]`.

An id is a key in a baseline file and a name on the command line, so its
characters are limited:

- A group name and a test name have lower case letters, digits and
  underscores.
- A parameter id has those and hyphens.

### Fixtures

The plugin provides two fixtures:

- `client`: the one `EndpointClient` of the run. Every test and every
  fixture uses the same client.
- `report`: takes the one result of the test.

You can write your own fixtures at any scope. They must be `async def` if
they use the client.

## Patterns

These examples show the cases that are easy to get wrong.

### Observe, do not judge

Report what the endpoint did. Do not assert that it did the right thing.

```python
# Correct: the baseline decides whether False is right for this model.
report.verdict(bool(response.tool_calls))

# Wrong: a model without tools gets status error, and no baseline can
# accept that.
assert response.tool_calls
report.verdict(True)
```

Use `assert` only for a step that must hold before the test can observe
anything. A failed `assert` gives the test status `error`, and an error
never matches a baseline.

### Report a rejection as a category

The client returns a rejection, such as a 400 status, as a response. Read
the status and report which outcome happened.

```python
@behavior_test(
    description="A request over the context length",
    result=ResultType.CATEGORY,
    default={"one_of": ["rejected"]},
)
async def test_over_length_request(client, report):
    response = await client.chat(LONG_PROMPT)
    report.category("rejected" if response.status == 400 else "accepted")
```

### Observe a failure of the endpoint

The client raises an `EndpointError` when the endpoint itself fails. Leave
it uncaught, and the test gets status `error`. Catch it only when the
failure is what the test observes.

```python
@behavior_test(
    description="A stream ends with the [DONE] marker",
    result=ResultType.CATEGORY,
    default={"one_of": ["complete"]},
)
async def test_stream_ends_with_the_marker(client, report):
    try:
        await client.chat_stream(QUESTION)
    except StreamError as error:
        report.category("incomplete", error)
    else:
        report.category("complete")
```

### Share one request between tests

Send an expensive request once in a class-scoped fixture. Each test of the
class reports one aspect of what the fixture returns.

```python
@group(description="One streamed request", name="streaming")
class TestStream:
    @pytest.fixture(scope="class")
    async def stream(self, client):
        return await client.chat_stream(QUESTION)

    @behavior_test(
        description="The stream has a finish reason",
        result=ResultType.CATEGORY,
        default={"one_of": ["stop"]},
    )
    async def test_finish_reason(self, stream, report):
        report.category(stream.finish_reason or "none")

    @behavior_test(
        description="The stream reports token usage",
        result=ResultType.VERDICT,
        default=True,
    )
    async def test_reports_usage(self, stream, report):
        report.verdict(stream.usage is not None)
```

A test must not depend on a test that ran before it. Take shared state from
a fixture, so that a test still works when it is selected alone.

### Report a pass rate

A test that samples model output flakes if it reports one verdict. Write a
loop, report the fraction as a number, and put the counts in the message.

```python
ATTEMPTS = 10


@behavior_test(
    description="Tool call arguments parse as JSON",
    result=ResultType.NUMBER,
    default="[0.9, 1]",
)
async def test_tool_arguments_parse(client, report):
    passed = 0
    for _ in range(ATTEMPTS):
        response = await client.chat(
            QUESTION, tools=[WEATHER_TOOL], tool_choice="required"
        )
        passed += arguments_parse(response)
    report.number(passed / ATTEMPTS, f"{passed} of {ATTEMPTS}")
```

The baseline is an interval on the fraction and not on a count, so it stays
valid when you change the number of attempts.

### Parametrize with explicit ids

Give each parameter an id when pytest's own id has characters that an id
does not allow, such as the dot in `0.5`.

```python
@pytest.mark.parametrize(
    "temperature",
    [pytest.param(0.0, id="zero"), pytest.param(0.5, id="half")],
)
@behavior_test(
    description="A temperature is accepted",
    result=ResultType.VERDICT,
    default=True,
)
async def test_temperature_is_accepted(temperature, client, report):
    response = await client.chat(QUESTION, temperature=temperature)
    report.verdict(response.ok)
```

### Read the records of a test's own requests

Most tests need only the response that the client returned. The list
`client.exchanges` holds a record of every request of the whole run, in
order, and the plugin never empties it. To read your own records, note the
length of the list before you send.

```python
before = len(client.exchanges)
await client.chat(QUESTION)
own = client.exchanges[before:]
```

Do not read the list from the front, and do not count it. What is there
depends on which tests and fixtures ran before.

## What is not allowed

Each of these stops the run at collection, before any request is sent. The
plugin lists every problem in one message.

- A test without the `@behavior_test` marker. Every test of a session with
  the plugin is a behavior test. Keep ordinary tests in a target that does
  not load the plugin.
- A marker without a description, with a result type that is not a
  `ResultType`, or with a default of the wrong form.
- A test that is not `async def`. A sync test that drives the client with
  its own event loop breaks the client for the next test.
- A `@pytest.mark.asyncio` marker with its own `loop_scope`. The client
  belongs to the session's loop.
- A `@group` marker without a description, or two `@group` markers that
  give one group name two descriptions.
- Two tests with the same id.
- A group name, test name or parameter id with characters outside its set.

Each of these gives the test status `error`, and the run fails:

- An uncaught exception, in the test or in a fixture. A failed `assert` is
  one.
- `pytest.skip()` or `pytest.xfail()` inside the test, or an xfail marker.
  A skip would remove the test's row. Every test runs on every model, and
  the baseline says what to expect where a model lacks a feature.
- A test that returns without a report, reports twice, or calls the method
  of another result type.
- A value that its type does not allow: a number that is not finite, an
  empty label, or a unit that is not a string.
- A task that the test started and did not wait for. The plugin cancels it.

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
  --model my-model
```

The session needs pytest-asyncio 0.26 or newer. The plugin stops a session
that lacks one of these settings with a message that names them.

The following table lists the plugin's flags.

| Flag                      | Meaning                                                              | Default                               |
|---------------------------|----------------------------------------------------------------------|---------------------------------------|
| `--url URL`               | The root URL of the endpoint, without `/v1`                          | Required                              |
| `--model NAME`            | The model name that every request carries                            | Required                              |
| `--tests ID_OR_GROUP`     | Run only this test id or group. Repeat the flag for more.            | Every test                            |
| `--results-file PATH`     | Where to write the results                                           | `endpoint_behavior_results.jsonl`     |
| `--recovery-wait SECONDS` | How long to wait for the endpoint after a failed health check        | 60                                    |

The id of a parametrized test without its parameter selects every
parameter: `--tests sampling/temperature_is_accepted`.

If the endpoint needs an API key, set the environment variable
`ENDPOINT_API_KEY`. There is no flag for it, because a flag shows in the
process list and in logs.

The following table lists the exit codes.

| Code | Meaning                                                                 |
|------|-------------------------------------------------------------------------|
| 0    | Pass: every result matches its baseline                                 |
| 1    | Fail: a result does not match, or a test has status `error`             |
| 10   | Incomplete: no result failed, and some tests did not run                |
| 4    | A usage error from pytest, such as a test that breaks a collection rule |
| 3    | An internal error in pytest or a plugin                                 |
| 2    | pytest was interrupted, or a test file failed to import                 |
| 5    | No test ran: the files hold none, or a filter fits none                 |

### Build target for a suite

No suite target exists yet, so the points below are requirements and not a
tested template. A build target for a suite must do the following:

- Pass the plugin flag and the three asyncio arguments from the command
  above in its `args`.
- Depend on `//max/tests/integration/test_common/endpoint_behavior`.
- Run all its test files in one session. A session that runs only some of
  the files writes a results file that looks complete.
- Not set `shard_count`. Each shard is its own session and writes its own
  partial results file.

## Read the results file

The results file is JSON Lines. Under Bazel it goes to the test's undeclared
outputs directory. The field `record` says what each line is:

1. The first line is the `run` record.
2. Each test adds one `result` line when it ends.
3. The last line is the `conclusion`.

A file without a conclusion is a run that died. The rows that it wrote are
still valid.

A run that stops at collection writes no file at all. That is the case for
a usage error, for a test file that fails to import and for files that hold
no test. A run whose filter fits no test is not such a case: it writes the
`run` record with `partial` set and the conclusion `incomplete`, and no
`result` line. The exit code is still 5.

The `run` record holds what the run was asked to do. The fields that need an
explanation are these:

- `selection`: the names given to `--tests`.
- `arguments`: the files and node ids that pytest was given, relative to
  pytest's root directory.
- `keyword_filter` and `marker_filter`: the expressions of `-k` and `-m`.
- `partial`: `true` when the run left tests out. A filter, a node id or a
  plugin that drops tests sets it. The conclusion of a partial run covers
  only the tests that ran.
- `groups`: the description of each group, or `null` for a group without a
  marker.

The following table lists the fields of a `result` line.

| Field         | Meaning                                                                    |
|---------------|----------------------------------------------------------------------------|
| `test_id`     | The id of the test                                                         |
| `group`       | The group name                                                             |
| `description` | The description from the marker                                            |
| `result_type` | `verdict`, `number` or `category`                                          |
| `value`       | The reported value, or `null` unless the status is `ok`                    |
| `unit`        | The unit of a number, if the test gave one                                 |
| `message`     | The note that the test gave with its result                                |
| `status`      | `ok`, `error` or `not_run`                                                 |
| `error`       | Why a test with status `error` failed                                      |
| `phase`       | Where it failed: `setup`, `call`, `teardown` or `health_check`             |
| `outcome`     | `match`, `mismatch`, `error` or `not_run`                                  |
| `direction`   | `below` or `above` for a number outside its interval                       |
| `baseline`    | The baseline that judged the result, as it was written                     |
| `duration_s`  | How long the test body ran                                                 |
| `position`    | The place of the test among those that started, from 1                     |

The conclusion follows from the outcomes:

- Fail: any outcome is `mismatch` or `error`.
- Incomplete: no outcome failed, and at least one is `not_run`. A run
  without a result is also incomplete, because it checked nothing.
- Pass: the run has a result, and every outcome is `match`.

## Messages and fixes

The first table lists the messages that stop a run before it starts. Each
names the test by its pytest node id.

| Message                                                    | Fix                                                                     |
|------------------------------------------------------------|-------------------------------------------------------------------------|
| `it has no @behavior_test marker`                          | Add the marker, or move the test to a target without the plugin         |
| `it has no description`                                    | Give the marker a description that is not empty                         |
| `its result type ... is not a ResultType`                  | Pass a member of `ResultType`, not a string                             |
| `its default is not a verdict` (or number, or category)    | Write the default in the form of the result type                        |
| `it is not an async def`                                   | Make the test `async def` and await the client                          |
| `its asyncio marker asks for the ... loop`                 | Remove `loop_scope` from the marker, or remove the marker               |
| `its group has no description`                             | Give the `@group` marker a description                                  |
| `its group ... has another description at ...`             | Use one description for one group name                                  |
| `its group name ... has characters other than ...`         | Pass a `name` with lower case letters, digits and underscores           |
| `its name ... has characters other than ...`               | Rename the test function                                                |
| `its parameter id ... has characters other than ...`       | Give the parameter an id with `pytest.param(..., id="...")`             |
| `its id ... is also the id of ...`                         | Rename one test, or put it in another group                             |
| `--tests names no test id and no group`                    | Check the name against the ids from `--collect-only`                    |
| `--url is required` or `--model is required`               | Pass the flag                                                           |
| `pytest-asyncio is not active`                             | Do not pass `-p no:asyncio`, and install pytest-asyncio 0.26 or newer   |
| `... is not a known setting`                               | Raise pytest-asyncio to 0.26 or newer                                   |
| `... is ... and not 'session'`                             | Pass both `-o asyncio_default_..._loop_scope=session` arguments         |
| `The asyncio mode is not auto`                             | Pass `--asyncio-mode=auto`                                              |

The second table lists what the `error` field of a row can hold.

| Error                                                                                         | Cause and fix                                                                                            |
|-----------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| The text of an exception                                                                      | The test or a fixture raised. Fix the test, or catch the error if the failure is what the test observes. |
| `pytest.skip and pytest.xfail are not allowed`                                                | Remove the skip or xfail. Let the test run and report.                                                   |
| `[XPASS(strict)]`                                                                             | The test passed with an xfail marker. Remove the marker.                                                 |
| `the test returned without a report`                                                          | Call one `report` method on every path through the test                                                  |
| `the test reported 2 results`                                                                 | Call `report` exactly once                                                                               |
| `the test reported a number, and its marker declares a verdict`                               | Call the method of the declared result type                                                              |
| `a number is finite`, `a verdict is True or False`, `a category is a label that is not empty` | Report a value that the type allows                                                                      |
| `a unit is a string`                                                                          | Pass the unit as a string                                                                                |
| `the test left 1 task(s) running`                                                             | Await every task that the test starts, or cancel it                                                      |
| `the endpoint failed the health check after the test`                                         | The endpoint went down during or after this test. Look at the endpoint's logs.                           |
| `the endpoint behavior plugin failed`                                                         | A fault in the plugin. The test may be correct. Report it to the owners of this directory.               |

A row with status `not_run` has no error. The summary at the end of pytest's
output says why the run stopped: the endpoint failed the health check before
the first test, or it did not recover after a failed check.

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

The plugin's own tests are in `test_plugin.py`, and the gate's are in
`test_gate.py`. Run both with this command:

```bash
./bazelw test //max/tests/integration/test_common/endpoint_behavior:all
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

The stub server cannot know the order of the requests, because another
process sends them. A specimen test names the answer that it wants in its
message, and `specimens/endpoint_script.py` picks the reply from that.

## Not built yet

Do not rely on these. Each one is planned and has no code:

- Baseline files for each model, with one row for each test. Until then a
  run is judged against the defaults in the markers.
- Pending tests and pending rows, which are recorded and do not gate.
- A command that writes observed values into a baseline file.
- A `profile` fixture that gives a test the parameters of a model, such as
  its context length.
- A seed for random inputs, and a helper for repeat loops.
- Tags on a group.
- A rule for `pytest.mark.skip` and `pytest.mark.skipif`. Today such a test
  gets status `error`.
- A saved copy of the exchanges of a failed row.
