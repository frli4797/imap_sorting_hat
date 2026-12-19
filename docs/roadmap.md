# Feature roadmap

Use this page to check what the team is building and what it plans to do next.
For available features, see [Usage and features](usage.md).
For design choices, see the [architecture decisions](architecture-decisions.md).

## Now

Work in progress.

- **Separate the frontend source from Python services.** Move browser files to
  `web/`. Keep the responsive inbox, the shared account API and one Docker image.

## Next

Planned work, in priority order.

1. **Show sorting history by account.** Show when the sorter ran and which
   moves succeeded. Flag results that need a manual check.
2. **Add retraining and re-indexing controls.** Let users rebuild the model or
   refresh the message index for one account. Leave other accounts unchanged.

## Later

Ideas to evaluate before scheduling work.

- **Alternative embedding providers.** Compare sorting accuracy on multilingual
  mail. Earlier tests with Ollama gave lower precision.
- **Development containers.** Check whether a shared environment makes it
  easier to set up and run the offline tests.
