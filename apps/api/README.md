# apps/api/

NestJS + TypeScript API with PostgreSQL (Prisma). Built in Phase 4.

- Auth and roles (issuer, verifier, admin)
- Documents, recipients, copies, lookups (audit log)
- BullMQ worker (Redis) that sends marking jobs to the imaging service
