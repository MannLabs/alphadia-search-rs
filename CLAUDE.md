# alphadia-search-rs

## Tests

Put the unit tests of a module in a separate `tests.rs` file, never in an inline `mod tests { ... }` block. Make the module a directory (`foo/mod.rs` and `foo/tests.rs`) and declare the tests in `mod.rs`:

```rust
#[cfg(test)]
mod tests;
```
