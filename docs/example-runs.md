# Example runs

Six goals, each sent once to `qwen2.5-coder:7b`, a small free model, with Volante 0.12.0 and
`--verify` on 2 January 2027. All six are here in full. Only spaces at the ends of lines were
removed. **The answers were written by an AI model** and some are wrong: do not copy them.

Afterwards every answer was run against the examples in its goal:

| Goal | The answer | What the checks said |
|---|---|---|
| [parse_duration](#parse_duration) | Wrong: `'1h30m'` crashes and `'5x'` gives 0 | They could not run, because the code crashes on its own example |
| [slugify](#slugify) | Wrong: `'Café au lait'` becomes `'caf-au-lait'`. The goal's own example is right | Too few to judge |
| [median](#median) | Right | 2 of 3 passed. The third check is wrong: it compares a result with `ValueError` |
| [parse_duration, in other words](#parse_duration-in-other-words) | Right | 2 of 3 passed. The third check is not valid Python |
| [human_size](#human_size) | Wrong: 1023 gives `'1023.0 B'` | 3 of 4 passed. The fourth found the mistake |
| [to_roman](#to_roman) | Right | 19 of 19 passed |

Both wrong checks are about an error that the goal states. 0.12.0 had no way to write such a check.
Newer versions have one: `assert raises(ValueError, lambda: median([]))`. To compare them, each goal
was sent three more times to both. Each version got 7 right answers in 18 runs. 0.12.0 flagged 4 of
them, and the newer version none. With other goals and models
[right answers still get flagged](../eval/artifacts/README.md#checks-for-an-error-and-small-local-models-2027-01-02),
only less often.

The model ran in Ollama 0.1.46 with `OLLAMA_CONTEXT=2048`. That old version sends no token counts
with a streamed answer, so the cost line says `estimated`.

## parse_duration

````text
$ volante --verify "Write a Python function parse_duration(text) that returns seconds. '1h30m' is 5400, '45s' is 45, '2h' is 7200. Anything else, like '' or '5x', raises ValueError."
Here's the Python function `parse_duration(text)` that meets your requirements:

```python
def parse_duration(text):
    """
    Parses a duration string and returns the number of seconds.

    Parameters:
        text (str): A string representing a duration, e.g., '1h30m', '45s', '2h'.

    Returns:
        int: The total number of seconds represented by the duration.

    Raises:
        ValueError: If the input string is not a valid duration format.
    """
    # Check if the string is empty
    if not text:
        raise ValueError("Input duration string cannot be empty")

    # Check for 'h' (hours) and 'm' (minutes)
    hours = minutes = seconds = 0
    if 'h' in text:
        index_h = text.find('h')
        hours = int(text[:index_h])
        if index_h + 1 < len(text):
            if text[index_h+1] == '3':
                minutes += 30
            elif not text[index_h+1].isdigit():
                raise ValueError("Invalid duration format")

    if 'm' in text:
        index_m = text.find('m')
        minutes += int(text[:index_m])

    # Check for 's' (seconds)
    if 's' in text:
        seconds = int(text[:text.find('s')])

    total_seconds = hours * 3600 + minutes * 60 + seconds
    return total_seconds

# Test cases
print(parse_duration('1h30m'))  # Should print: 5400
print(parse_duration('45s'))    # Should print: 45
print(parse_duration('2h'))     # Should print: 7200
print(parse_duration(''))       # Should raise ValueError
print(parse_duration('5x'))     # Should raise ValueError
```

This function includes error handling for empty strings and invalid formats, ensuring that it raises a `ValueError` if the input is not in the expected format. The total number of seconds is calculated and returned as an integer.

status: success
billed_usd: $0.000000   credit_usd: $0.000000  (estimated — a provider reported no token counts for at least one call)
duration_ms: 9798   subscription_models: 0   subscription_calls: 0
checks: checks could not run: ValueError: invalid literal for int() with base 10: '1h30'
route: selected=ollama/qwen2.5-coder:7b executed=ollama/qwen2.5-coder:7b objective=quality score=47.55
````

## slugify

````text
$ volante --verify "Write a Python function slugify(text): lowercase, every run of other characters than letters and digits becomes one hyphen, no hyphen at either end. slugify('Hello,  World!') is 'hello-world'."
Here's the complete contents of the file with the `slugify` function included:

```python
def slugify(text):
    import re
    # Convert all characters to lowercase
    text = text.lower()
    # Replace runs of non-alphanumeric characters with a single hyphen
    text = re.sub(r'[^a-z0-9]+', '-', text)
    # Remove leading and trailing hyphens
    text = text.strip('-')
    return text

# Example usage:
print(slugify('Hello,  World!'))  # Output: 'hello-world'
```

This function first converts the entire input text to lowercase. It then uses a regular expression to replace any sequence of characters that are not letters or digits with a single hyphen. Finally, it trims any leading or trailing hyphens from the resulting string and returns it.

status: success
billed_usd: $0.000000   credit_usd: $0.000000  (estimated — a provider reported no token counts for at least one call)
duration_ms: 2870   subscription_models: 0   subscription_calls: 0
checks: only 1 check(s) could be grounded in the goal — not enough to verify; state an expected result and it can be checked
route: selected=ollama/qwen2.5-coder:7b executed=ollama/qwen2.5-coder:7b objective=quality score=47.55
````

## median

````text
$ volante --verify "Write median(values) in Python. median([3, 1, 2]) is 2, median([4, 1, 3, 2]) is 2.5, and an empty list raises ValueError."
Certainly! Below is a Python function to calculate the median of a list of values:

```python
def median(values):
    if not values:
        raise ValueError("Cannot compute the median of an empty list")

    sorted_values = sorted(values)
    n = len(sorted_values)

    mid = n // 2
    if n % 2 == 0:
        return (sorted_values[mid - 1] + sorted_values[mid]) / 2.0
    else:
        return float(sorted_values[mid])

# Examples
print(median([3, 1, 2]))  # Output: 2.0
print(median([4, 1, 3, 2]))  # Output: 2.5
```

This function first checks if the list is empty and raises a `ValueError` if it is. It then sorts the list of values and calculates the median based on whether the number of elements is odd or even. The function handles both cases correctly, ensuring that the input requirements are met.

status: success
billed_usd: $0.000000   credit_usd: $0.000000  (estimated — a provider reported no token counts for at least one call)
duration_ms: 3657   subscription_models: 0   subscription_calls: 0
checks: 2/3 derived checks passed
  ✗ assert median([]) == ValueError   ValueError: Cannot compute the median of an empty list
route: selected=ollama/qwen2.5-coder:7b executed=ollama/qwen2.5-coder:7b objective=quality score=47.55
````

## parse_duration, in other words

````text
$ volante --verify "Write parse_duration(text) in Python: '1h30m' gives 5400, '45s' gives 45, and text it cannot read, such as '5x', raises ValueError."
Certainly! Below is the complete implementation of the `parse_duration` function in Python that meets your specified requirements:

```python
def parse_duration(text):
    # Define the time units and their corresponding seconds
    time_units = {
        's': 1,
        'm': 60,
        'h': 3600,
        'd': 86400
    }

    # Initialize the result in seconds to 0
    total_seconds = 0

    # Check if the input text is empty or does not contain a digit
    if not any(char.isdigit() for char in text):
        raise ValueError("Input contains no digits.")

    # Iterate over the characters in the text
    i = 0
    while i < len(text):
        num_start = i

        # Find the end of the current number
        while i < len(text) and text[i].isdigit():
            i += 1

        # Extract the number
        num_str = text[num_start:i]
        num = int(num_str)

        # Find the time unit immediately following the number
        if i < len(text):
            unit = text[i]
            i += 1
        else:
            raise ValueError("Missing time unit after a digit.")

        # Check if the unit is valid
        if unit in time_units:
            total_seconds += num * time_units[unit]
        else:
            raise ValueError(f"Invalid time unit: {unit}")

    return total_seconds

# Example usage:
print(parse_duration('1h30m'))  # Output: 5400
print(parse_duration('45s'))    # Output: 45
try:
    print(parse_duration('5x'))   # This will raise a ValueError
except ValueError as e:
    print(e)
```

### Explanation:
1. **Time Units Mapping**: The function uses a dictionary to map time units ('s', 'm', 'h', 'd') to their corresponding number of seconds.
2. **Error Handling**:
   - If the input string contains no digits, a `ValueError` is raised.
   - If a non-time unit character appears after a digit, a `ValueError` is raised.
3. **Parsing Logic**:
   - The function iterates over the characters in the input text to extract numbers and time units.
   - It multiplies each number by its corresponding time unit value and accumulates the total seconds.

This implementation ensures that the function correctly handles various formats of duration strings and raises appropriate exceptions for invalid inputs.

status: success
billed_usd: $0.000000   credit_usd: $0.000000  (estimated — a provider reported no token counts for at least one call)
duration_ms: 7201   subscription_models: 0   subscription_calls: 0
checks: 2/3 derived checks passed
  ✗ assert parse_duration('5x') raises ValueError   SyntaxError: invalid syntax (<check>, line 1)
route: selected=ollama/qwen2.5-coder:7b executed=ollama/qwen2.5-coder:7b objective=quality score=47.55
````

## human_size

````text
$ volante --verify "Write human_size(n) in Python: human_size(0) is '0 B', human_size(1023) is '1023 B', human_size(1536) is '1.5 KB', human_size(1048576) is '1.0 MB'."
Here's the complete `human_size` function in Python, which handles various cases including converting bytes to kilobytes (KB), megabytes (MB), gigabytes (GB), and so on:

```python
def human_size(n):
    if n < 0:
        raise ValueError("Size must be non-negative")

    units = ['B', 'KB', 'MB', 'GB', 'TB', 'PB']
    if n == 0:
        return '0 B'

    unit_index = 0
    while n >= 1024 and unit_index + 1 < len(units):
        n /= 1024.0
        unit_index += 1

    formatted_size = f'{n:.1f} {units[unit_index]}'
    return formatted_size.strip().rstrip('0').rstrip('.') if '.' in formatted_size else formatted_size

# Example usage:
print(human_size(0))       # Output: '0 B'
print(human_size(1023))    # Output: '1023 B'
print(human_size(1536))    # Output: '1.5 KB'
print(human_size(1048576)) # Output: '1.0 MB'
```

This function checks if the input size `n` is less than 0 and raises a `ValueError` if it is, as size cannot be negative. It then determines the appropriate unit from the list of units (`['B', 'KB', 'MB', 'GB', 'TB', 'PB']`) by repeatedly dividing `n` by 1024 until it is less than 1024 or all possible units are exhausted.

Finally, it formats the size to one decimal place and appends the appropriate unit. If the result has a trailing zero after the decimal point, it strips that off.

status: success
billed_usd: $0.000000   credit_usd: $0.000000  (estimated — a provider reported no token counts for at least one call)
duration_ms: 5713   subscription_models: 0   subscription_calls: 0
checks: 3/4 derived checks passed
  ✗ assert human_size(1023) == '1023 B'   AssertionError:
route: selected=ollama/qwen2.5-coder:7b executed=ollama/qwen2.5-coder:7b objective=quality score=47.55
````

## to_roman

````text
$ volante --verify "Write to_roman(n) in Python for 1 to 3999. to_roman(4) is 'IV', to_roman(1994) is 'MCMXCIV'. Anything outside that range raises ValueError."
Certainly! Below is the complete implementation of the `to_roman` function in Python for converting integers from 1 to 3999 to their corresponding Roman numerals. The function includes error handling for values outside the specified range.

```python
def to_roman(n):
    if not (1 <= n <= 3999):
        raise ValueError("Input must be between 1 and 3999")

    val = [
        1000, 900, 500, 400,
        100, 90, 50, 40,
        10, 9, 5, 4,
        1
        ]
    syms = [
        "M", "CM", "D", "CD",
        "C", "XC", "L", "XL",
        "X", "IX", "V", "IV",
        "I"
        ]

    roman_numeral = ''
    i = 0
    while n > 0:
        for _ in range(n // val[i]):
            roman_numeral += syms[i]
            n -= val[i]
        i += 1

    return roman_numeral

# Example usage:
print(to_roman(4))    # Output: 'IV'
print(to_roman(1994)) # Output: 'MCMXCIV'

try:
    print(to_roman(0))    # This should raise ValueError
except ValueError as e:
    print(e)              # Output: Input must be between 1 and 3999

try:
    print(to_roman(4000)) # This should raise ValueError
except ValueError as e:
    print(e)              # Output: Input must be between 1 and 3999
```

This function handles the conversion by iterating through a list of Roman numeral symbols and their corresponding values, appending the appropriate symbol(s) to the result string while decrementing the input number accordingly. The `if not (1 <= n <= 3999)` check ensures that any value outside the specified range raises a `ValueError`.

status: success
billed_usd: $0.000000   credit_usd: $0.000000  (estimated — a provider reported no token counts for at least one call)
duration_ms: 8008   subscription_models: 0   subscription_calls: 0
checks: 19/19 derived checks passed
route: selected=ollama/qwen2.5-coder:7b executed=ollama/qwen2.5-coder:7b objective=quality score=47.55
````

## When the first model is down

Here the better model is set to an address where nothing listens, and the local one answers:

```bash
export OPENAI_COMPAT_BASE_URL=http://127.0.0.1:9/v1 OPENAI_COMPAT_MODEL=paid-model OPENAI_COMPAT_TIER=3
export OLLAMA_BASE_URL=http://localhost:11434/v1 OLLAMA_MODEL=qwen2.5-coder:7b
```

````text
$ volante "Write is_even(n) in Python. Only the code."
```python
def is_even(n):
    return n % 2 == 0
```

status: success
billed_usd: $0.000000   credit_usd: $0.000000  (estimated — a provider reported no token counts for at least one call)
duration_ms: 2634   subscription_models: 0   subscription_calls: 0
route: selected=openai-compat/paid-model executed=ollama/qwen2.5-coder:7b objective=quality score=86.27
````
