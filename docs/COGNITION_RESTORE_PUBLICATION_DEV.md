# CE-STATE DEV: publication point of a restored memory

Use real backup/restore and sealed-memory helper functions only in temporary
directories with synthetic data. Inject local storage-write exceptions
before the first restored object and after one has been written. Compare
direct restore with preparing and verifying an isolated generation, then
publishing only via one pointer replacement. Check active IDs, not an HTTP
health response. Independently test repeated restores in the same second
and whether prior recovery copies remain distinguishable.

Gate for the staging prototype: each failed attempt leaves the complete
old active ID set; a successful attempt exposes the complete new set only
after verification. This test never runs a service, production script,
migration or deployment. It tests synchronous I/O exceptions, not power-loss
durability; production needs a maintenance barrier, writer isolation, fsync,
full scope validation and an explicit stopped state when no generation can
be verified. For the direct restore, inspection of code is not evidence that
this occurred on a real VPS.
