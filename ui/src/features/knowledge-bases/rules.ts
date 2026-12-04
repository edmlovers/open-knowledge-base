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

// Same rules as the server: plain lowercase Postgres identifiers, and a
// table may be qualified with its schema.
const IDENTIFIER = '[a-z_][a-z0-9_]{0,62}'
const TABLE_PATTERN = new RegExp(`^${IDENTIFIER}(\\.${IDENTIFIER})?$`)
const COLUMN_PATTERN = new RegExp(`^${IDENTIFIER}$`)

export function tableNameError(table: string): string | undefined {
  if (table.length === 0) return 'Enter the name of the table you created'
  if (!TABLE_PATTERN.test(table)) {
    return 'Use lowercase letters, digits and _, as table or schema.table'
  }
  return undefined
}

export function columnError(column: string): string | undefined {
  if (!COLUMN_PATTERN.test(column)) return 'Use lowercase letters, digits and _'
  return undefined
}

export const DEFAULT_FIELD_MAPPING = {
  primaryKeyField: 'id',
  vectorField: 'embedding',
  textField: 'text',
  metadataField: 'metadata',
} as const
