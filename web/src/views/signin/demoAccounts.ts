// The demo accounts the seed creates (backend/seed/accounts.py), listed on the sign-in pages
// so anyone trying the public demo can get in. These passwords are public on purpose and
// open nothing but demo data. Each email and password stays a plain string literal: a test
// checks this file against the seed, the README and CI.

import type { SessionRole } from "../../api/types.ts";

export interface DemoAccount {
  role: SessionRole;
  name: string;
  email: string;
  password: string;
  /** What this account is good for in the demo, if anything in particular. */
  note?: string;
}

export const DEMO_CUSTOMERS: readonly DemoAccount[] = [
  {
    role: "customer",
    name: "Uma Patel",
    email: "uma.patel.1@example.com",
    password: "demo-customer-pass", // gitleaks:allow
    note: "The chat's suggestions use her orders.",
  },
  {
    role: "customer",
    name: "Nadia Lovelace",
    email: "nadia.lovelace.2@example.com",
    password: "demo-customer-pass", // gitleaks:allow
  },
  {
    role: "customer",
    name: "Uma Singh",
    email: "uma.singh.3@example.com",
    password: "demo-customer-pass", // gitleaks:allow
  },
  {
    role: "customer",
    name: "Nadia Haddad",
    email: "nadia.haddad.4@example.com",
    password: "demo-customer-pass", // gitleaks:allow
  },
];

export const DEMO_STAFF: readonly DemoAccount[] = [
  {
    role: "staff",
    name: "Store staff",
    email: "staff@example.com",
    password: "demo-staff-pass", // gitleaks:allow
  },
];

export function demoAccountsFor(role: SessionRole): readonly DemoAccount[] {
  return role === "customer" ? DEMO_CUSTOMERS : DEMO_STAFF;
}
