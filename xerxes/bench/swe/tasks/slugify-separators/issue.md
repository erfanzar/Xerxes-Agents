slugify() in src/slug.ts produces repeated dashes for runs of spaces or punctuation (e.g. "Hello  World" gives "hello--world"). Slugs must use single dashes between words.
