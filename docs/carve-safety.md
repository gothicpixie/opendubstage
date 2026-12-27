# Carve command: preserve the two input files

`opendubstage carve SOURCE SIDECHAIN OUTPUT` writes a float derivative, not an
in-place edit. Give it a new output path in a trusted directory. It refuses
an output that names either input, including equivalent relative paths and
existing hardlinks. Final-component output symlinks (including dangling links)
and nonregular destinations are rejected. Both inputs must be regular files.
The input paths and device/inode identities are checked again after processing;
a replaced input refuses publication. These checks are not source content
hashes and do not prove concurrent in-place edits did not occur.

A preexisting output is now refused by default. For a deliberate update to a
**distinct regular** destination, pass `--overwrite`:

```sh
opendubstage carve source.wav sidechain.wav derivative.wav
opendubstage carve source.wav sidechain.wav derivative.wav --overwrite
```

`--overwrite` never authorizes replacing either input. The usual new-output
command, sample rate, number of frames, channel layout, float encoding and DSP
are unchanged. This flag is the explicit opt-in for reruns that replace an
existing derivative; no unrequested replacement occurs in default mode.

The command encodes into an exclusively created private temporary file beside
the destination, with the same file extension so the container inference is
unchanged. Only after successful encoding and the identity/target recheck is
the derivative installed. In default mode a same-directory hard link creates
the final directory entry without overwriting any competing file, including an
entry that appears after the recheck; a filesystem without hard-link support
fails rather than falling back to a destructive write. With explicit overwrite,
`os.replace` atomically replaces the destination directory entry, not its
symlink or hardlink target. A failed encoding or publication leaves the previous
regular output untouched, and the command removes only its owned staging file
on normal exception unwinding. Replacement output inherits the new private
staging file mode rather than the prior file mode.

This is local derivative-writing safety, **not** a hostile-filesystem sandbox,
a full source-identity lock, crash-durable transaction, or promise of no
leftover temporary files after a process kill. Ancestor-directory renames,
symlinks, other concurrent mutations, abrupt loss of permissions and power
failure are outside the guarantee. Use a trusted local output directory and
retain source backups. The CLI still has the same existing full-array input
memory behavior and does not itself establish listening quality.
