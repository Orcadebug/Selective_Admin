# GPU Worker Runner Notes

Use VS Code with the Colab extension connected to a GPU runtime.

For each mission in `gpu/missions/pending/`:

1. Read the mission markdown.
2. Sync/copy the latest repository files to a remote Colab directory, preferably `/content/research_worker`.
3. Run the listed commands from the synced repo root.
4. Save the full result markdown to `gpu/results/<mission-id>.md` in the local repo.
5. Move the mission to `gpu/missions/done/` or clearly mark completion in the result.

The canonical source code is the local repo. Report required fixes instead of making untracked remote-only edits.
