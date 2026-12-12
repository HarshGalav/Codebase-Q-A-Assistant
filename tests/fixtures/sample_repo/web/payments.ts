export interface Payment {
  id: string;
  amount: number;
}

export class PaymentError extends Error {}

export function charge(p: Payment): Payment {
  if (p.amount <= 0) {
    throw new PaymentError('amount must be positive');
  }
  return p;
}
