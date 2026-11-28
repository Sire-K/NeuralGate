use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Bool(bool),
    Str(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    Route { target: String },
    Deny { reason: String },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    Let,
    If,
    Then,
    Else,
    End,
    Route,
    Deny,
    And,
    Or,
    EqEq,
    Gt,
    Lt,
    Eq,
    LParen,
    RParen,
    Ident(String),
    Int(i64),
    Str(String),
    Bool(bool),
    Eof,
}

pub fn lex(input: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let mut chars = input.char_indices().peekable();

    while let Some(&(_, ch)) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            continue;
        }
        if ch == '#' {
            while let Some(&(_, c)) = chars.peek() {
                chars.next();
                if c == '\n' {
                    break;
                }
            }
            continue;
        }
        if ch == '"' {
            chars.next();
            let mut s = String::new();
            let mut closed = false;
            while let Some((_, c)) = chars.next() {
                if c == '"' {
                    closed = true;
                    break;
                }
                s.push(c);
            }
            if !closed {
                return Err("Unterminated string literal".into());
            }
            tokens.push(Token::Str(s));
            continue;
        }
        if ch.is_ascii_digit() {
            let start = chars.peek().unwrap().0;
            let mut end = start;
            while let Some(&(idx, c)) = chars.peek() {
                if c.is_ascii_digit() {
                    end = idx + c.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            let val: i64 = input[start..end]
                .parse()
                .map_err(|_| "Invalid integer literal".to_string())?;
            tokens.push(Token::Int(val));
            continue;
        }
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = chars.peek().unwrap().0;
            let mut end = start;
            while let Some(&(idx, c)) = chars.peek() {
                if c.is_ascii_alphanumeric() || c == '_' || c == '.' {
                    end = idx + c.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            let word = &input[start..end];
            let tok = match word {
                "LET" => Token::Let,
                "IF" => Token::If,
                "THEN" => Token::Then,
                "ELSE" => Token::Else,
                "END" => Token::End,
                "ROUTE" => Token::Route,
                "DENY" => Token::Deny,
                "AND" => Token::And,
                "OR" => Token::Or,
                "true" => Token::Bool(true),
                "false" => Token::Bool(false),
                _ => Token::Ident(word.to_string()),
            };
            tokens.push(tok);
            continue;
        }

        chars.next();
        match ch {
            '(' => tokens.push(Token::LParen),
            ')' => tokens.push(Token::RParen),
            '>' => tokens.push(Token::Gt),
            '<' => tokens.push(Token::Lt),
            '=' => {
                if let Some(&(_, '=')) = chars.peek() {
                    chars.next();
                    tokens.push(Token::EqEq);
                } else {
                    tokens.push(Token::Eq);
                }
            }
            other => return Err(format!("Unexpected character: '{other}'")),
        }
    }

    tokens.push(Token::Eof);
    Ok(tokens)
}

#[derive(Debug, Clone)]
pub enum Expr {
    Literal(Value),
    Var(String),
    Or(Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Eq(Box<Expr>, Box<Expr>),
    Gt(Box<Expr>, Box<Expr>),
    Lt(Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let {
        name: String,
        expr: Expr,
    },
    If {
        cond: Expr,
        then_branch: Vec<Stmt>,
        else_branch: Vec<Stmt>,
    },
    Route {
        target: String,
    },
    Deny {
        reason: String,
    },
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or(&Token::Eof)
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        while *self.peek() != Token::Eof {
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        match self.advance() {
            Token::Let => {
                let name = match self.advance() {
                    Token::Ident(n) => n,
                    other => return Err(format!("Expected identifier after LET, got {other:?}")),
                };
                if self.advance() != Token::Eq {
                    return Err("Expected '=' in LET statement".into());
                }
                let expr = self.parse_or()?;
                Ok(Stmt::Let { name, expr })
            }
            Token::If => {
                let cond = self.parse_or()?;
                if self.advance() != Token::Then {
                    return Err("Expected THEN after IF condition".into());
                }
                let mut then_branch = Vec::new();
                let mut else_branch = Vec::new();
                while !matches!(self.peek(), Token::Else | Token::End | Token::Eof) {
                    then_branch.push(self.parse_stmt()?);
                }
                if *self.peek() == Token::Else {
                    self.advance();
                    while !matches!(self.peek(), Token::End | Token::Eof) {
                        else_branch.push(self.parse_stmt()?);
                    }
                }
                if self.advance() != Token::End {
                    return Err("Expected END to close IF block".into());
                }
                Ok(Stmt::If {
                    cond,
                    then_branch,
                    else_branch,
                })
            }
            Token::Route => match self.advance() {
                Token::Str(target) => Ok(Stmt::Route { target }),
                other => Err(format!("Expected target string after ROUTE, got {other:?}")),
            },
            Token::Deny => match self.advance() {
                Token::Str(reason) => Ok(Stmt::Deny { reason }),
                other => Err(format!("Expected reason string after DENY, got {other:?}")),
            },
            other => Err(format!("Unexpected token at statement start: {other:?}")),
        }
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_and()?;
        while *self.peek() == Token::Or {
            self.advance();
            let rhs = self.parse_and()?;
            expr = Expr::Or(Box::new(expr), Box::new(rhs));
        }
        Ok(expr)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_cmp()?;
        while *self.peek() == Token::And {
            self.advance();
            let rhs = self.parse_cmp()?;
            expr = Expr::And(Box::new(expr), Box::new(rhs));
        }
        Ok(expr)
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Token::EqEq => {
                    self.advance();
                    expr = Expr::Eq(Box::new(expr), Box::new(self.parse_primary()?));
                }
                Token::Gt => {
                    self.advance();
                    expr = Expr::Gt(Box::new(expr), Box::new(self.parse_primary()?));
                }
                Token::Lt => {
                    self.advance();
                    expr = Expr::Lt(Box::new(expr), Box::new(self.parse_primary()?));
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.advance() {
            Token::Int(n) => Ok(Expr::Literal(Value::Int(n))),
            Token::Bool(b) => Ok(Expr::Literal(Value::Bool(b))),
            Token::Str(s) => Ok(Expr::Literal(Value::Str(s))),
            Token::Ident(name) => Ok(Expr::Var(name)),
            Token::LParen => {
                let inner = self.parse_or()?;
                if self.advance() != Token::RParen {
                    return Err("Expected ')'".into());
                }
                Ok(inner)
            }
            other => Err(format!("Unexpected token in expression: {other:?}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    LoadConst(Value),
    LoadVar(String),
    StoreVar(String),
    Or,
    And,
    Eq,
    Gt,
    Lt,
    JumpIfFalse(usize),
    Jump(usize),
    EmitRoute(String),
    EmitDeny(String),
}

#[derive(Debug, Clone)]
pub struct Program {
    pub ops: Vec<Op>,
}

pub fn compile(source: &str) -> Result<Program, String> {
    let tokens = lex(source)?;
    let mut parser = Parser::new(tokens);
    let stmts = parser.parse_program()?;
    let mut ops = Vec::new();
    compile_stmts(&stmts, &mut ops);
    Ok(Program { ops })
}

fn compile_stmts(stmts: &[Stmt], ops: &mut Vec<Op>) {
    for stmt in stmts {
        match stmt {
            Stmt::Let { name, expr } => {
                compile_expr(expr, ops);
                ops.push(Op::StoreVar(name.clone()));
            }
            Stmt::Route { target } => {
                ops.push(Op::EmitRoute(target.clone()));
            }
            Stmt::Deny { reason } => {
                ops.push(Op::EmitDeny(reason.clone()));
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                compile_expr(cond, ops);
                let jif_idx = ops.len();
                ops.push(Op::JumpIfFalse(0));

                compile_stmts(then_branch, ops);

                let jmp_end_idx = ops.len();
                ops.push(Op::Jump(0));

                let else_start = ops.len();
                ops[jif_idx] = Op::JumpIfFalse(else_start);

                compile_stmts(else_branch, ops);

                let end_pos = ops.len();
                ops[jmp_end_idx] = Op::Jump(end_pos);
            }
        }
    }
}

fn compile_expr(expr: &Expr, ops: &mut Vec<Op>) {
    match expr {
        Expr::Literal(v) => ops.push(Op::LoadConst(v.clone())),
        Expr::Var(name) => ops.push(Op::LoadVar(name.clone())),
        Expr::Or(l, r) => {
            compile_expr(l, ops);
            compile_expr(r, ops);
            ops.push(Op::Or);
        }
        Expr::And(l, r) => {
            compile_expr(l, ops);
            compile_expr(r, ops);
            ops.push(Op::And);
        }
        Expr::Eq(l, r) => {
            compile_expr(l, ops);
            compile_expr(r, ops);
            ops.push(Op::Eq);
        }
        Expr::Gt(l, r) => {
            compile_expr(l, ops);
            compile_expr(r, ops);
            ops.push(Op::Gt);
        }
        Expr::Lt(l, r) => {
            compile_expr(l, ops);
            compile_expr(r, ops);
            ops.push(Op::Lt);
        }
    }
}

pub fn eval(program: &Program, inputs: HashMap<String, Value>) -> Result<Option<Decision>, String> {
    let mut vars = inputs;
    let mut stack: Vec<Value> = Vec::new();
    let mut ip = 0;

    while ip < program.ops.len() {
        match &program.ops[ip] {
            Op::LoadConst(v) => {
                stack.push(v.clone());
                ip += 1;
            }
            Op::LoadVar(name) => {
                let val = vars
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("Unknown variable '{name}'"))?;
                stack.push(val);
                ip += 1;
            }
            Op::StoreVar(name) => {
                let val = stack.pop().ok_or("Stack underflow on StoreVar")?;
                vars.insert(name.clone(), val);
                ip += 1;
            }
            Op::Or => {
                let b = pop_bool(&mut stack)?;
                let a = pop_bool(&mut stack)?;
                stack.push(Value::Bool(a || b));
                ip += 1;
            }
            Op::And => {
                let b = pop_bool(&mut stack)?;
                let a = pop_bool(&mut stack)?;
                stack.push(Value::Bool(a && b));
                ip += 1;
            }
            Op::Eq => {
                let b = stack.pop().ok_or("Stack underflow on Eq")?;
                let a = stack.pop().ok_or("Stack underflow on Eq")?;
                stack.push(Value::Bool(a == b));
                ip += 1;
            }
            Op::Gt => {
                let b = pop_int(&mut stack)?;
                let a = pop_int(&mut stack)?;
                stack.push(Value::Bool(a > b));
                ip += 1;
            }
            Op::Lt => {
                let b = pop_int(&mut stack)?;
                let a = pop_int(&mut stack)?;
                stack.push(Value::Bool(a < b));
                ip += 1;
            }
            Op::JumpIfFalse(target) => {
                let cond = pop_bool(&mut stack)?;
                if !cond {
                    ip = *target;
                } else {
                    ip += 1;
                }
            }
            Op::Jump(target) => {
                ip = *target;
            }
            Op::EmitRoute(target) => return Ok(Some(Decision::Route { target: target.clone() })),
            Op::EmitDeny(reason) => return Ok(Some(Decision::Deny { reason: reason.clone() })),
        }
    }

    Ok(None)
}

fn pop_bool(stack: &mut Vec<Value>) -> Result<bool, String> {
    match stack.pop() {
        Some(Value::Bool(b)) => Ok(b),
        other => Err(format!("Expected Bool on stack, got {other:?}")),
    }
}

fn pop_int(stack: &mut Vec<Value>) -> Result<i64, String> {
    match stack.pop() {
        Some(Value::Int(n)) => Ok(n),
        other => Err(format!("Expected Int on stack, got {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_heavy_code_to_rtx5050_and_light_to_npu() {
        let policy = r#"
            LET is_heavy = tokens > 1000 OR intent == "code"
            IF is_heavy THEN
                ROUTE "rtx5050-qwen3b"
            ELSE
                ROUTE "npu-fast"
            END
        "#;

        let prog = compile(policy).expect("compile failed");

        let mut heavy_inputs = HashMap::new();
        heavy_inputs.insert("tokens".into(), Value::Int(1200));
        heavy_inputs.insert("intent".into(), Value::Str("chat".into()));
        assert_eq!(
            eval(&prog, heavy_inputs).unwrap(),
            Some(Decision::Route {
                target: "rtx5050-qwen3b".into()
            })
        );

        let mut light_inputs = HashMap::new();
        light_inputs.insert("tokens".into(), Value::Int(120));
        light_inputs.insert("intent".into(), Value::Str("chat".into()));
        assert_eq!(
            eval(&prog, light_inputs).unwrap(),
            Some(Decision::Route {
                target: "npu-fast".into()
            })
        );
    }
}
