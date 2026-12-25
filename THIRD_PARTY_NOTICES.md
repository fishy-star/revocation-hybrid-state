# Third-party notices

## split-prefill

`swap/cache.py` adapts the cache snapshot and rebuild code from
[split-prefill](https://github.com/kirillTerra/split-prefill) (commit
`22de30d112c43f132ace0f6ac756acc022bdd5a6`), the reference implementation for Afendulev et al.,
*What Attention Recalls and Recurrence Controls in Hybrid Language Models*. `pipeline.py` imports
the reference dataset generator and scorers at runtime from a local clone in
`_reference/split-prefill` (not included in this repository; see README). split-prefill is
distributed under the following license:

```
MIT License

Copyright (c) 2026 the split-prefill authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
