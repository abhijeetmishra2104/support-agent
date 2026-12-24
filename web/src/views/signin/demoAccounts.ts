// The demo accounts the seed creates (backend/seed/accounts.py), offered as one-press tiles
// on the sign-in pages so anyone trying the public demo can get in. These passwords are
// public on purpose and open nothing but demo data. Each email and password stays a plain
// string literal: a test checks this file against the seed, the README and CI.

import type { SessionRole } from "../../api/types.ts";

export interface DemoAccount {
  role: SessionRole;
  name: string;
  email: string;
  password: string;
  /** One line on the sign-in tile saying who this account is in the demo. */
  description: string;
}

export const DEMO_CUSTOMERS: readonly DemoAccount[] = [
  {
    role: "customer",
    name: "Uma Patel",
    email: "uma.patel.1@example.com",
    password: "demo-customer-pass", // gitleaks:allow
    description: "Demo customer: the chat's suggestions use her orders",
  },
  {
    role: "customer",
    name: "Nadia Lovelace",
    email: "nadia.lovelace.2@example.com",
    password: "demo-customer-pass", // gitleaks:allow
    description: "Demo customer with a partly refunded order",
  },
  {
    role: "customer",
    name: "Uma Singh",
    email: "uma.singh.3@example.com",
    password: "demo-customer-pass", // gitleaks:allow
    description: "Demo customer with two recent refunds",
  },
  {
    role: "customer",
    name: "Nadia Haddad",
    email: "nadia.haddad.4@example.com",
    password: "demo-customer-pass", // gitleaks:allow
    description: "Demo customer with an order of exactly $100",
  },
];

export const DEMO_STAFF: readonly DemoAccount[] = [
  {
    role: "staff",
    name: "Store staff",
    email: "staff@example.com",
    password: "demo-staff-pass", // gitleaks:allow
    description: "Answers handed-over tickets and sees usage",
  },
];

export function demoAccountsFor(role: SessionRole): readonly DemoAccount[] {
  return role === "customer" ? DEMO_CUSTOMERS : DEMO_STAFF;
}
