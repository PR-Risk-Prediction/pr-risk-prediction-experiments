# active-learning

Active learning experiments. They live in a teammate's private repository for now and will move here.

## Moving them in

`git subtree` copies another repository into a folder of this one. Remove this placeholder in the same
change, because the folder must not exist yet:

```bash
git rm -r active-learning
git commit -m "Make room for the active learning experiments"
git remote add al-source <URL of the teammate's repository>
git fetch al-source
git subtree add --prefix=active-learning al-source main --squash
git remote remove al-source
```

`--squash` brings the files as one commit. Leave it out to keep the full history. Before either, check
the other repository's history for secrets and large data files, because they come along.

## Once it is here

The repository rules apply ([README](../README.md)). The area keeps its own README and environment
files. Machine paths go in `local.toml`. Data and outputs stay in ignored folders, so add this area's
`data/` and `runs/` folders to the root `.gitignore` the way cf-study's are.
