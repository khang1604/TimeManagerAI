import { neon } from '@neondatabase/serverless';

const CREATE_TABLE_SQL = `
  CREATE TABLE IF NOT EXISTS schedule_events (
    event_id TEXT PRIMARY KEY,
    student_id TEXT NOT NULL,
    title TEXT NOT NULL,
    event_type TEXT NOT NULL,
    start_at TEXT NOT NULL,
    end_at TEXT NOT NULL,
    difficulty INTEGER,
    location_id TEXT,
    is_fixed INTEGER NOT NULL DEFAULT 0,
    priority INTEGER NOT NULL DEFAULT 3,
    source TEXT NOT NULL DEFAULT 'web',
    status TEXT NOT NULL DEFAULT 'confirmed'
  )
`;

export default async function handler(req, res) {
  const dbUrl = process.env.DATABASE_URL || process.env.POSTGRES_URL;
  if (!dbUrl) {
    return res.status(503).json({ error: 'DATABASE_URL not configured' });
  }

  const sql = neon(dbUrl);
  await sql(CREATE_TABLE_SQL);

  const studentId = String(req.query?.student_id || req.body?.student_id || 'SV001');

  if (req.method === 'GET') {
    const rows = await sql`
      SELECT event_id, student_id, title, event_type, start_at, end_at,
             difficulty, location_id, is_fixed, priority, source, status
      FROM schedule_events
      WHERE student_id = ${studentId}
      ORDER BY start_at ASC
      LIMIT 100
    `;
    return res.status(200).json({ events: rows });
  }

  if (req.method === 'POST') {
    const events = (Array.isArray(req.body?.events) ? req.body.events : []).slice(0, 100);
    let saved = 0;
    for (let i = 0; i < events.length; i += 1) {
      const ev = events[i];
      const eid = String(ev.event_id || `WEB_${Date.now()}_${i + 1}`);
      await sql`
        INSERT INTO schedule_events (
          event_id, student_id, title, event_type, start_at, end_at,
          difficulty, location_id, is_fixed, priority, source, status
        ) VALUES (
          ${eid}, ${studentId}, ${String(ev.title || 'Sự kiện')},
          ${String(ev.event_type || 'work')}, ${String(ev.start_at)}, ${String(ev.end_at)},
          ${ev.difficulty ?? null}, ${ev.location_id ?? null},
          ${ev.is_fixed ? 1 : 0}, ${Number(ev.priority || 3)},
          ${String(ev.source || 'web')}, 'confirmed'
        )
        ON CONFLICT (event_id) DO UPDATE SET
          title = EXCLUDED.title,
          event_type = EXCLUDED.event_type,
          start_at = EXCLUDED.start_at,
          end_at = EXCLUDED.end_at,
          difficulty = EXCLUDED.difficulty,
          location_id = EXCLUDED.location_id,
          status = 'confirmed'
      `;
      saved += 1;
    }
    return res.status(200).json({ saved });
  }

  if (req.method === 'DELETE') {
    const eventId = req.query?.event_id ? String(req.query.event_id).trim() : '';
    if (eventId) {
      await sql`DELETE FROM schedule_events WHERE student_id = ${studentId} AND event_id = ${eventId}`;
      return res.status(200).json({ deleted: true, event_id: eventId });
    }
    await sql`DELETE FROM schedule_events WHERE student_id = ${studentId}`;
    return res.status(200).json({ deleted: true });
  }

  return res.status(405).json({ error: 'Method not allowed' });
}
