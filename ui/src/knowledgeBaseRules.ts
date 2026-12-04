// Same limits as Bedrock's CreateKnowledgeBase, so names and descriptions
// move between the two without surprises.
export const NAME_PATTERN = /^([0-9a-zA-Z][_-]?){1,100}$/
export const DESCRIPTION_MAX = 200

export function nameError(name: string): string | undefined {
  if (name.length === 0) return 'Enter a name'
  if (!NAME_PATTERN.test(name)) {
    return 'Use up to 100 letters and digits; a single - or _ may follow each one'
  }
  return undefined
}

/** A default name in the style of Bedrock's console: `knowledge-base-` plus a random suffix. */
export function suggestedName(): string {
  const suffix = Math.random().toString(36).slice(2, 7)
  return `knowledge-base-${suffix}`
}
